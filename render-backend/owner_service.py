"""Serve the existing API and an isolated owner inbox on the same origin."""
import asyncio
import json
import logging
import secrets
from concurrent.futures import ThreadPoolExecutor
from main import app, get_mongo_db, rz_client
from owner_access import install
from owner_api import register
from capture_jobs import register_checks

logger = logging.getLogger(__name__)
push_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="hke-alert")

def deliver(label, fn, *args):
    push_pool.submit(fn, *args)

notify = register(app, get_mongo_db, install(app), deliver)
queue_capture = register_checks(app, get_mongo_db, rz_client, notify)

def contact(data):
    notify("enquiry", secrets.token_hex(16), data.get("destination") or "Website enquiry",
           data.get("name") or "Contact request", data.get("message",""), data.get("phone",""),data.get("name",""),data.get("startDate",""),data.get("endDate",""))

def itinerary(data):
    notify("enquiry", secrets.token_hex(16), data.get("destination") or "Trip planner",
           str(data.get("travellers") or "?")+" travellers", data.get("startDate") or "Flexible dates",
           data.get("phone",""),data.get("name",""),data.get("startDate",""),data.get("endDate",""))

def change(data):
    notify("enquiry", secrets.token_hex(16), "Itinerary change",
           data.get("booking_ref",""), data.get("request_text",""), data.get("customer_phone",""))

def adventure(data):
    customer = data.get("customer") or {}
    notify("enquiry", secrets.token_hex(16), customer.get("destination") or "Adventure enquiry",
           customer.get("name",""), customer.get("startDate",""), customer.get("phone",""),customer.get("name",""),customer.get("startDate",""),customer.get("endDate",""))

def verified(data):
    order, payment = data.get("razorpay_order_id"), data.get("razorpay_payment_id")
    if order and payment:
        notify("payment", order+"|"+payment, "Payment signature verified",order,"Capture checked separately")

def confirmation(data):
    payment = data.get("payment") or {}
    queue_capture(payment.get("razorpayOrderId"), payment.get("razorpayPaymentId"))

HANDLERS = {"/api/contact":contact, "/api/leads":contact, "/api/ai/itinerary":itinerary,
            "/api/request-itinerary-change":change, "/api/adventure/enquiry":adventure,
            "/api/payment/verify":verified, "/api/adventure/payment/verify":verified,
            "/api/payment/save-confirmation":confirmation}

class OwnerEvents:
    """Observe successful submissions only. Never rewrite a customer request or response."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        handler = HANDLERS.get(scope.get("path")) if scope["type"]=="http" and scope["method"]=="POST" else None
        if not handler:
            return await self.app(scope,receive,send)
        body = bytearray()
        success = False
        async def observe_request():
            nonlocal body
            message = await receive()
            if body is not None and message["type"]=="http.request":
                part = message.get("body",b"")
                if len(body)+len(part)>2_000_000:
                    body=None
                    logger.warning("Owner event skipped for oversized submission")
                else:
                    body.extend(part)
            return message

        async def observe_response(message):
            nonlocal success
            if message["type"]=="http.response.start":
                success = 200 <= message["status"] < 300
            await send(message)

        await self.app(scope,observe_request,observe_response)
        if success and body:
            try:
                data=json.loads(body)
                if isinstance(data,dict):
                    await asyncio.to_thread(handler,data)
            except Exception:
                logger.warning("Unable to record owner event for %s",scope["path"])

app.add_middleware(OwnerEvents)
