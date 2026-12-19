'use strict';
(()=>{
 const circuit=document.getElementById('circuit');
 if(circuit){
   const bits=[...circuit.querySelectorAll('[data-in]')];
   const neurons=[...circuit.querySelectorAll('[data-unit]')];
   const pressed=b=>b.getAttribute('aria-pressed')==='true';
   function draw(){
     bits.forEach(b=>b.textContent=Number(pressed(b)));
     const i=2*Number(pressed(bits[0]))+Number(pressed(bits[1]));
     const logit=window.xorModel.data[i].reduce((sum,value,j)=>{
       circuit.querySelectorAll('.g'+j).forEach(path=>path.classList.toggle('off',!pressed(neurons[j])));
       return sum+(pressed(neurons[j])?value:0);
     },window.xorModel.bias);
     const answer=Number(logit>=0);
     document.getElementById('choice').textContent=answer;
     const output=document.getElementById('current');
     output.textContent='Logit '+(logit<0?'−':'+')+Math.abs(logit).toFixed(3);
     output.setAttribute('aria-label','Output class '+answer+', '+output.textContent);
   }
   for(const node of [...bits,...neurons])node.addEventListener('click',()=>{node.setAttribute('aria-pressed',String(!pressed(node)));draw()});
   document.getElementById('reset').addEventListener('click',()=>{
     for(const b of bits)b.setAttribute('aria-pressed','false');
     for(const b of neurons)b.setAttribute('aria-pressed','true');
     draw();
   });
   draw();
 }
 const filters=[...document.querySelectorAll('[data-filter]')];
 filters.forEach(btn=>btn.addEventListener('click',()=>{
   filters.forEach(b=>b.setAttribute('aria-pressed',String(b===btn)));
   document.querySelectorAll('[data-section]').forEach(row=>row.hidden=btn.dataset.filter!=='all'&&row.dataset.section!==btn.dataset.filter);
 }));
 const search=document.getElementById('search');
 if(search){
   const run=()=>{
     const q=search.value.trim().toLowerCase();
     const rows=[...document.querySelectorAll('.paper')];
     rows.forEach(row=>row.hidden=!row.textContent.toLowerCase().includes(q));
     document.querySelector('.count').textContent=rows.filter(row=>!row.hidden).length+' of '+rows.length+' papers';
   };
   search.addEventListener('input',run);run();
 }
 document.querySelectorAll('.task-list input').forEach((el,i)=>{
   const key='black-box-ai/'+location.pathname.split('/').pop()+'/'+i;
   try{el.checked=localStorage.getItem(key)==='yes'}catch(e){}
   el.addEventListener('change',()=>{try{localStorage.setItem(key,el.checked?'yes':'no')}catch(e){}});
 });
})();
