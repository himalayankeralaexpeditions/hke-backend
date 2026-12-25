"""Owner-only enquiry management. Amounts are integer paise. Dates use IST."""
import logging, re, threading, time
from datetime import datetime, timedelta, timezone, date
from fastapi import Header, HTTPException

IST=timezone(timedelta(hours=5,minutes=30))
STAGES=('New','Contacted','Quotation Sent','Confirmed','Lost')
log=logging.getLogger(__name__)

def valid(ok):
    if not ok:
        raise HTTPException(422,'Check enquiry fields')

def clean_date(value):
    if not value:return ''
    valid(re.fullmatch(r'\d{4}-\d\d-\d\d',value))
    try:date.fromisoformat(value)
    except ValueError:raise HTTPException(422,'Check date') from None
    return value

def changes(data,current):
    def field(k,n):
        v=data.get(k,'')
        valid(isinstance(v,str) and len(v)<=n)
        return v.strip()
    stage=field('stage',24)
    valid(stage in STAGES)
    phone=field('phone',20)
    valid(not phone or re.fullmatch('[0-9]{8,15}',phone))
    start,end=clean_date(field('start',10)),clean_date(field('end',10))
    valid(not (start and end) or start<=end)
    due=data.get('due')
    valid(due is None or type(due) is int and 0<due<253402300800000)
    if stage in ('Confirmed','Lost'):due=None
    if due and due!=current.get('due'):valid(due>time.time()*1000)
    update=dict(stage=stage,customer=field('customer',100),phone=phone,start=start,end=end,
                notes=field('notes',2000),due=due)
    if due!=current.get('due'):update['reminded']=False
    for key in ('sale','cost'):
        v=data.get(key)
        valid(v is None or type(v) is int and 0<=v<=10**12)
        update[key]=v
    update['confirmed']=((current.get('confirmed') or datetime.now(IST).strftime('%Y-%m')) if stage=='Confirmed' else '')
    return update

def remind(store,send):
    row=store.find_one_and_update({'kind':'enquiry','due':{'$gt':0,'$lte':int(time.time()*1000)},'reminded':False},
                                  {'$set':{'reminded':True}},sort=[('due',1)])
    if row:send('followup')
    return bool(row)

def install_leads(app,db,owner,send):
    def store():return db()['owner_events']

    @app.post('/api/admin/owner/manage')
    def manage(data:dict,authorization:str=Header(default='')):
        owner(authorization)
        ref=data.get('id')
        valid(isinstance(ref,str) and re.fullmatch('[0-9a-f]{64}',ref))
        version=data.get('version')
        valid(type(version) is int and version>=0)
        query={'_id':ref,'kind':'enquiry','version':version or {'$exists':False}}
        current=store().find_one(query)
        if current:
            update=changes(data,current)
            if store().update_one(query,{'$set':update,'$inc':{'version':1}}).matched_count:
                return {'ok':True}
        raise HTTPException(409,'Reopen the latest enquiry before saving')

    @app.post('/api/admin/owner/leads')
    def leads(data:dict,authorization:str=Header(default='')):
        owner(authorization)
        stage,q,offset=data.get('stage',''),data.get('q',''),data.get('offset',0)
        valid(isinstance(q,str) and type(offset) is int)
        valid(stage in ('','Due',*STAGES) and len(q)<=100 and offset>=0)
        query={'kind':'enquiry'}
        if stage=='Due':query['due']={'$gt':0,'$lte':int(time.time()*1000)}
        elif stage=='New':query['stage']={'$in':[None,'New']}
        elif stage:query['stage']=stage
        if q.strip():
            query['$or']=[{key:{'$regex':re.escape(q.strip()),'$options':'i'}} for key in ('customer','phone','title','note')]
        items=list(store().find(query,{'_id':0}).sort([('due',1) if stage=='Due' else ('at',-1),('_id',1)]).skip(offset).limit(51))
        return {'ok':True,'items':items[:50],'more':len(items)>50}

    @app.get('/api/admin/owner/month')
    def month(month:str,authorization:str=Header(default='')):
        owner(authorization)
        valid(re.fullmatch(r'[0-9]{4}-(0[1-9]|1[012])',month))
        total=sales=profit=missing=0
        for item in store().find({'kind':'enquiry','stage':'Confirmed','confirmed':month},{'sale':1,'cost':1}):
            total+=1
            if item.get('sale') is not None:sales+=item['sale']
            if item.get('sale') is None or item.get('cost') is None:missing+=1
            else:profit+=item['sale']-item['cost']
        due=store().count_documents({'kind':'enquiry','due':{'$gt':0,'$lte':int(time.time()*1000)}})
        return dict(ok=True,total=total,sales=sales,profit=profit,missing=missing,due=due)

    stop=threading.Event()
    def worker():
        while not stop.is_set():
            try:
                if remind(store(),send):continue
            except Exception:log.warning('Follow-up check unavailable')
            stop.wait(30)
    @app.on_event('startup')
    def start_leads():
        stop.clear()
        threading.Thread(target=worker,daemon=True,name='follow-ups').start()
    @app.on_event('shutdown')
    def stop_leads():stop.set()
