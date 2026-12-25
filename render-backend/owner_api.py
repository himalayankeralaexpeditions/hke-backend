"""Mount on the same HTTPS origin as the owner UI. No credentials in this module."""
from owner_push import identity
from tempfile import NamedTemporaryFile
import hashlib, logging, os, re, time
from pathlib import Path
from urllib.parse import urlsplit
from fastapi import Request, Header, HTTPException
from fastapi.staticfiles import StaticFiles

log=logging.getLogger(__name__)
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def allowed(endpoint):
    try:
        u=urlsplit(endpoint)
        return (u.scheme=='https' and (u.netloc in {'fcm.googleapis.com','web.push.apple.com','updates.push.services.mozilla.com'} or (re.fullmatch(r'wns[0-9]*-[a-z0-9-]+\.notify\.windows\.com',u.netloc) is not None and u.path=='/w/' and u.query.startswith('token='))) and u.path.startswith('/') and len(u.path)>1 and not u.fragment and endpoint.isascii() and all(32<ord(c)<127 and ord(c)!=92 for c in endpoint))
    except ValueError:return False

def register(app,db,authenticate,background):
    def owner(auth):
        session=authenticate(auth)
        if not isinstance(session,dict) or not session.get('username'):
            raise HTTPException(401,'Sign in required')
        if session['username']!='owner':
            raise HTTPException(403,'Owner access required')
    def deliver(doc,kind):
        from pywebpush import webpush, WebPushException
        sub=doc['sub']
        if not allowed(sub['endpoint']):return
        try:
            with NamedTemporaryFile(suffix='.pem') as key_file:
                key_file.write(identity(db)[1])
                key_file.flush()
                webpush(subscription_info=sub,data=kind,vapid_private_key=key_file.name,
                vapid_claims={'sub':'mailto:info@himalayankeralaexpeditions.com'},ttl=3600,timeout=10)
        except WebPushException as err:
            if getattr(getattr(err,'response',None),'status_code',0) in (404,410):
                db()['owner_devices'].delete_one({'_id':doc['_id']})
            raise
    def emit(kind,ref,title,note='',detail='',phone='',customer='',start='',end=''):
        if kind not in ('enquiry','payment','booking') or not ref:raise ValueError('Missing event id or unknown kind')
        row=dict(id=digest(kind+'|'+str(ref)),kind=kind,at=int(time.time()*1000),read=False,
                 title=str(title or 'Trip request')[:255],note=str(note)[:160],detail=str(detail)[:2400],
                 phone=re.sub('[^0-9]','',str(phone or ''))[:15])
        if kind=='enquiry':
            row.update(customer=str(customer or '')[:100],start=str(start or '')[:10],end=str(end or '')[:10],stage='New')
        result=db()['owner_events'].update_one({'_id':row['id']},{'$setOnInsert':row},upsert=True)
        if result.upserted_id is None:return
        background('owner_delivery',deliver_all,kind)
    def deliver_all(kind):
        for device in db()['owner_devices'].find({}):
            try:deliver(device,kind)
            except Exception:log.warning('Owner push failed. Check notification configuration.')
    def notify(*args):
        try:emit(*args)
        except Exception:log.warning('Owner activity could not be stored')
    @app.get('/api/admin/owner/events')
    def events(authorization:str=Header(default='')):
        owner(authorization)
        return {'ok':True,'items':list(db()['owner_events'].find({}, {'_id':0}).sort('at',-1).limit(100))}
    @app.post('/api/admin/owner/read')
    def read(data:dict,authorization:str=Header(default='')):
        owner(authorization)
        ids=data.get('ids')
        if not isinstance(ids,list) or len(ids)>100 or not all(isinstance(i,str) and re.fullmatch('[0-9a-f]{64}',i) for i in ids):
            raise HTTPException(400,'Invalid selection')
        db()['owner_events'].update_many({'_id':{'$in':ids}},{'$set':{'read':True}})
        return {'ok':True}
    @app.get('/api/admin/owner/key')
    def key(authorization:str=Header(default='')):
        owner(authorization)
        return {'ok':True,'key':identity(db)[0]}
    @app.post('/api/admin/owner/subscribe')
    def subscribe(data:dict,authorization:str=Header(default='')):
        key(authorization)
        url=data.get('endpoint','')
        keys=data.get('keys',{})
        if not isinstance(url,str) or len(url)>4096 or not allowed(url) or not isinstance(keys,dict) or not all(
            isinstance(keys.get(k),str) and re.fullmatch(r'[A-Za-z0-9_-]{12,160}={0,2}',keys[k]) for k in ['auth','p256dh']):
            raise HTTPException(400,'Invalid subscription')
        doc={'_id':digest(url),'sub':{'endpoint':url,'keys':{k:keys[k] for k in ['auth','p256dh']}}}
        try:deliver(doc,'test')
        except Exception as exc:
            status=getattr(getattr(exc,'response',None),'status_code',None)
            log.warning('Owner test push failed: %s status=%s', type(exc).__name__, status)
            if status in (404,410):
                raise HTTPException(410,'Subscription expired') from None
            if status in (401,403):
                raise HTTPException(502,'Push authorization failed') from None
            raise HTTPException(503,'Test push failed') from None
        db()['owner_devices'].replace_one({'_id':doc['_id']},doc,upsert=True)
        return {'ok':True}
    from threading import Lock
    from collections import OrderedDict
    buckets=OrderedDict()
    guard=Lock()
    @app.post('/api/enquiries')
    def submit(data:dict,request:Request):
        if data.get('consent') is not True:raise HTTPException(422,'Contact consent required')
        def field(key,size):
            item=data.get(key)
            if not isinstance(item,str) or not item.strip() or len(item)>size:raise HTTPException(422,'Check '+key)
            return item.strip()
        name=field('name',70)
        phone=field('phone',15)
        title=field('destination',255)
        summary=field('summary',2200)
        nonce=field('requestId',32)
        if not re.fullmatch('[0-9]{8,15}',phone) or not re.fullmatch('[a-f0-9]{32}',nonce):raise HTTPException(422,'Check number and request identifier')
        address=request.client.host if request.client else 'local'
        now=time.monotonic()
        with guard:
            entries=[t for t in buckets.get(address,[]) if t>now-60]
            if len(entries)>=10:raise HTTPException(429,'Please wait before trying again')
            buckets[address]=entries+[now]
            buckets.move_to_end(address)
            if len(buckets)>4096:buckets.popitem(last=False)
        ref=digest('planner|'+nonce+'|'+phone+'|'+name+'|'+title+'|'+summary)
        code='HKE-'+ref[:12].upper()
        try:
            emit('enquiry',ref,title,name+' · '+code,'Website · Callback requested\n'+summary,phone,name)
        except Exception:
            raise HTTPException(503,'Unable to confirm submission') from None
        return {'ok':True,'reference':code}
    from owner_leads import install_leads
    install_leads(app,db,owner,deliver_all)
    app.mount('/owner',StaticFiles(directory=str(Path(__file__).parent/'app'),html=True),name='hke-owner')
    return notify

def captured_booking(db,client,notify,order_id,payment_id):
    """Run after the booking is saved. Require matching payment signature event and provider capture."""
    if not client or not re.fullmatch('pay_[a-zA-Z0-9]+',payment_id) or not order_id:return False
    pair=order_id+'|'+payment_id
    event=db()['owner_events'].find_one({'_id':digest('payment|'+pair)})
    if not event:return False
    result=client.payment.fetch(payment_id)
    if result.get('status')!='captured' or result.get('order_id')!=order_id or result.get('currency')!='INR' or result.get('id')!=payment_id:return False
    order=client.order.fetch(order_id)
    if order.get('id')!=order_id or order.get('currency')!='INR' or order.get('amount')!=result.get('amount') or not result.get('amount'):return False
    notes=order.get('notes') or {}
    notify('booking',order_id,notes.get('trip_name') or 'Trip booking','Captured · ₹{:,.2f}'.format(result['amount']/100),order_id,notes.get('customer_phone',''))
    return True
