"""Owner-only session handling, separate from customer and legacy admin auth."""
import os
import secrets
import time
import threading
from collections import deque
from fastapi import Header, HTTPException, Request, Response

def install(app):
    sessions = {}
    attempts = deque()
    lock = threading.Lock()

    @app.post('/api/admin/owner/login')
    def login(data: dict, response: Response):
        response.headers['Cache-Control'] = 'no-store'
        password = os.environ.get('HKE_OWNER_PASSWORD', '')
        if len(password) < 16:
            raise HTTPException(503, 'Owner sign-in is not configured')
        now = time.monotonic()
        with lock:
            while attempts and now - attempts[0] >= 60:
                attempts.popleft()
            if len(attempts) >= 8:
                raise HTTPException(429, 'Wait one minute before signing in again')
            attempts.append(now)
            supplied = data.get('password')
            if (not isinstance(supplied, str) or len(supplied)>512
                    or not secrets.compare_digest(password.encode(), supplied.encode())
                    or data.get('username') != 'owner'):
                raise HTTPException(401, 'Invalid sign-in')
            attempts.pop()
            for key, expiry in list(sessions.items()):
                if expiry <= now:
                    del sessions[key]
            if len(sessions) >= 16:
                del sessions[next(iter(sessions))]
            token = secrets.token_urlsafe(32)
            sessions[token] = now + 8 * 3600
        return {'ok': True, 'token': token}

    def authenticate(auth):
        with lock:
            if not auth.startswith('Bearer ') or sessions.get(auth[7:],0) <= time.monotonic():
                raise HTTPException(401, 'Sign in required')
        return {'username':'owner'}

    @app.post('/api/admin/owner/logout')
    def logout(authorization: str = Header(default='')):
        authenticate(authorization)
        with lock:
            sessions.pop(authorization[7:], None)
        return {'ok': True}

    return authenticate
