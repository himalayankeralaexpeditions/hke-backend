self.addEventListener('push',event=>{
 const type=event.data?event.data.text():'';
 const message={followup:'Enquiry follow-up due',enquiry:'New enquiry',booking:'Booking confirmed',payment:'Payment signature verified',test:'Notifications are on'}[type]||'New activity';
 event.waitUntil(self.registration.showNotification('HKE Business Manager',{body:message+' · Open to review',icon:'./icon.png'}))
});
self.addEventListener('notificationclick',event=>{
 event.notification.close();
 event.waitUntil((async()=>{const url=self.registration.scope;
 for(const w of await clients.matchAll({type:'window',includeUncontrolled:true})){
 if(w.url.startsWith(url)){w.postMessage('refresh');return w.focus()}}
 return clients.openWindow(url)})())
})
