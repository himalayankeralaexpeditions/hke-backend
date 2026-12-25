const stages=['New','Contacted','Quotation Sent','Confirmed','Lost'];
const ist=t=>new Date(t+19800000).toISOString().slice(0,16);
const money=n=>(n/100).toLocaleString('en-IN',{style:'currency',currency:'INR',minimumFractionDigits:0});
const when=t=>new Date(t).toLocaleString('en-IN',{timeZone:'Asia/Kolkata',day:'numeric',month:'short',hour:'numeric',minute:'2-digit'});
let leads=[],page=0,more=false,activeLead=null,listRequest=0,reportRequest=0;
function resetLeads(){
 listRequest++;reportRequest++;leads=[];activeLead=null;page=0;filter='all';
 $('edit').reset();$('edit').hidden=true;$('find').reset();$('summary').textContent='';$('due').textContent='Follow-ups';$('month').value=ist(Date.now()).slice(0,7)
}
for(const stage of stages){
 $('stage').add(new Option(stage,stage));$('scope').add(new Option(stage,stage))
}
resetLeads();
async function listLeads(target=page){
 const seq=++listRequest;
 const result=await api('owner/leads',{q:$('query').value.trim(),stage:$('scope').value,offset:target*50});
 if(seq!==listRequest||filter!=='enquiry')return;
 leads=result.items;more=result.more;page=target;render()
}
async function report(){
 const seq=++reportRequest,m=$('month').value;
 if(!m)return;
 const r=await api('owner/month?month='+encodeURIComponent(m));
 if(seq!==reportRequest)return;
 $('due').textContent=r.due+' due now';
 $('due').classList.toggle('urgent',r.due>0);
 const box=$('summary');box.replaceChildren();
 for(const [label,value] of [['Confirmed',r.total],['Sales',money(r.sales)],['Gross profit',money(r.profit)]]){
  const d=node('div','');d.append(node('small',label),node('b',value));box.append(d)
 }
 $('missing').textContent=r.missing?r.missing+' incomplete. Sales include entered prices. Profit includes only trips with both amounts.':''
}
$('month').onchange=run(report);
$('find').onsubmit=e=>{e.preventDefault();run(()=>listLeads(0))()};
$('scope').onchange=run(()=>listLeads(0));
$('query').onsearch=run(()=>listLeads(0));
$('prev').onclick=run(()=>listLeads(page-1));
$('next').onclick=run(()=>listLeads(page+1));
$('due').onclick=()=>{$('query').value='';$('scope').value='Due';choose('enquiry');$('activity').scrollIntoView({block:'start'})};
function prepare(x){
 activeLead=x;$('edit').hidden=false;$('saveError').textContent='';
 for(const k of ['customer','phone','start','end','notes'])$(k).value=x[k]||'';
 $('stage').value=x.stage||'New';
 $('dueAt').value=x.due?ist(x.due):'';
 for(const k of ['sale','cost'])$(k).value=x[k]==null?'':(x[k]/100).toFixed(2);
 stageChanged()
}
function stageChanged(){
 const closed=['Confirmed','Lost'].includes($('stage').value);
 $('dueAt').disabled=closed;
 $('dueLabel').hidden=closed;
 $('stageInfo').textContent=closed?'Saving clears the follow-up.':''
}
$('stage').onchange=stageChanged;
$('edit').onsubmit=async e=>{
 e.preventDefault();const x=activeLead,g=generation;
 if(!x||$('save').disabled)return;
 const values={id:x.id,version:x.version||0};
 for(const k of ['customer','phone','start','end','stage','notes'])values[k]=$(k).value.trim();
 values.phone=values.phone.replace(/[+ ()-]/g,'');
 for(const k of ['sale','cost'])values[k]=$(k).value===''?null:Math.round(Number($(k).value)*100);
 const due=$('dueAt').value;
 values.due=due&&!$('dueAt').disabled?Date.parse(due+':00+05:30'):null;
 const err=$('saveError');err.textContent='';
 if(values.start&&values.end&&values.end<values.start){err.textContent='End date must follow the start date.';return}
 if(values.phone&&!/^\d{8,15}$/.test(values.phone)){err.textContent='Enter 8 to 15 phone digits.';return}
 if(values.due&&values.due!==x.due&&values.due<=Date.now()){err.textContent='Choose a future follow-up time in India.';return}
 $('save').disabled=$('close').disabled=true;
 try{
  await api('owner/manage',values);
  if(g!==generation)return;
  if(activeLead===x)$('popup').close();
  $('status').textContent='Enquiry saved.';
  await refresh().catch(()=>{$('status').textContent='Saved. Refresh to see the latest list.'})
 }catch(error){if(g===generation)err.textContent=error.message}
 finally{$('save').disabled=$('close').disabled=false}
};
