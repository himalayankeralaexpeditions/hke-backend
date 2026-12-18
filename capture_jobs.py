"""Persistent checks for saved bookings. No charges or payment changes."""
import logging, re, secrets, threading, time
from owner_api import captured_booking, digest

log = logging.getLogger(__name__)
DELAYS = (15, 45, 120, 300, 900, 1800, 3600, 7200, 14400, 28800, 28800)

def enqueue(db, order, payment):
    if not re.fullmatch(r'order_[a-zA-Z0-9]+', order or '') or not re.fullmatch(r'pay_[a-zA-Z0-9]+', payment or ''):
        return False
    try:
        db()['owner_capture_jobs'].update_one(
            {'_id':digest(order+'|'+payment)},
            {'$setOnInsert':dict(order=order,payment=payment,due=time.time(),tries=0,state='waiting')},
            upsert=True)
        return True
    except Exception:
        log.exception('Could not queue booking check')
        return False

def process(db, client, notify):
    store = db()
    queue = store['owner_capture_jobs']
    now = time.time()
    lease = secrets.token_hex(16)
    job = queue.find_one_and_update(
        {'state':'waiting','due':{'$lte':now}},
        {'$set':{'due':now+180,'lease':lease}},sort=[('due',1)])
    if not job:
        return False
    key = {'_id':job['_id'],'lease':lease}
    try:
        captured = captured_booking(db,client,notify,job['order'],job['payment'])
        if captured and store['owner_events'].find_one({'_id':digest('booking|'+job['order'])}):
            queue.delete_one(key)
            return True
    except Exception:
        log.warning('Provider or storage unavailable during booking check')
    attempt = job['tries']
    fields = {'tries':attempt+1}
    if attempt < len(DELAYS):
        fields['due'] = time.time()+DELAYS[attempt]
    else:
        fields['state'] = 'review'
        log.warning('Booking check needs manual review')
    queue.update_one(key,{'$set':fields})
    return True

def register_checks(app, db, client, notify):
    stop = threading.Event()
    def loop():
        indexed = False
        while not stop.is_set():
            try:
                if not indexed:
                    db()['owner_capture_jobs'].create_index([('state',1),('due',1)])
                    indexed = True
                if process(db,client,notify):
                    continue
            except Exception:
                log.warning('Booking check worker unavailable')
            stop.wait(10)
    @app.on_event('startup')
    def start_checks():
        stop.clear()
        threading.Thread(target=loop,name='hke-capture-checks',daemon=True).start()
    @app.on_event('shutdown')
    def stop_checks():
        stop.set()
    return lambda order,payment:enqueue(db,order,payment)
