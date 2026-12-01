// Data-binding tests use a minimal DOM adapter; this is not a browser/layout test.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const vm=require('node:vm');
const path=require('node:path');
class Element {
 constructor(){this.value='';this.text='';this.html='';this.children=[];this.dataset={};this.events={};this.hidden=false;this.disabled=false;}
 set textContent(s){this.text=String(s);this.html='';this.children=[];}
 get textContent(){return this.text+this.children.map(c=>c.textContent??'').join('');}
 set innerHTML(s){this.html=String(s);this.text='';this.children=[];}
 get innerHTML(){return this.html;}
 replaceChildren(...children){this.text='';this.html='';this.children=children;}
 append(...children){this.children.push(...children);}
 addEventListener(name,fn){this.events[name]=fn;}
}
async function setup(){
 const html=await fs.readFile('docs/index.html','utf8');const elements={};const translated=[];
 for(const match of html.matchAll(/<([a-z][\w-]*)([^>]*)>/gi)){
  const attrs=match[2];const id=/\bid="([^"]+)"/.exec(attrs)?.[1];const key=/data-i18n="([^"]+)"/.exec(attrs)?.[1];
  const el=id?(elements[id]??=new Element()):new Element();
  if(key){el.dataset.i18n=key;el.textContent=html.slice(match.index+match[0].length).split('<')[0];translated.push(el);}
 }
 for(const [id,value]of Object.entries({language:'ja',variant:'full',seed:'42',stage:'0',prompt:'0',layer:'0',head:'0',query:''}))elements[id].value=value;
 const errors=[];
 const context=vm.createContext({document:{documentElement:{lang:'ja'},getElementById:id=>elements[id],querySelectorAll:()=>translated,createElement:()=>new Element(),createTextNode:text=>({textContent:text})},localStorage:{getItem:()=>null,setItem:()=>{}},console:{error:e=>errors.push(e)},fetch:async url=>({ok:true,json:async()=>JSON.parse(await fs.readFile(path.join('docs',url),'utf8'))})});
 vm.runInContext(await fs.readFile('docs/app.js','utf8'),context);
 for(let i=0;i<50 && !vm.runInContext('run !== null',context);i++)await new Promise(r=>setTimeout(r,10));
 assert.equal(errors.length,0);assert.ok(vm.runInContext('run !== null',context),'initial run loaded');
 return {elements,context,translated,errors};
}
test('default Japanese, real initialization and final-stage records',async()=>{
 const {elements:e,context:c}=await setup();
 const r=JSON.parse(await fs.readFile('docs/data/runs/full-seed-42.json','utf8'));
 assert.equal(vm.runInContext('document.documentElement.lang',c),'ja');
 assert.equal(e.sampleText.textContent,r.history[0].samples[0].text);
 assert.match(e.parameterStat.textContent,/421,632/);
 e.stage.value='8';e.stage.events.input();
 assert.equal(e.sampleText.textContent,r.history[8].samples[0].text);
 assert.match(e.stageOutput.textContent,/1,228,800/);
 assert.match(e.lossChart.innerHTML,/1.9006/);
 assert.match(e.comparisonBody.innerHTML,/1.8714/);
});
test('run, prompt, head, layer and query controls bind to actual checkpoint data',async()=>{
 const {elements:e,context:c}=await setup();
 e.variant.value='local';e.seed.value='17';await e.variant.events.change();
 e.stage.value='8';e.prompt.value='1';e.stage.events.input();
 const r=JSON.parse(await fs.readFile('docs/data/runs/local-seed-17.json','utf8'));
 assert.equal(e.sampleText.textContent,r.history[8].samples[1].text);
 e.layer.value='1';e.head.value='3';e.query.value='0';e.query.events.change();
 const expected=r.history[8].observations[1].attention[1][3][17][16].toFixed(7);
 assert.ok(e.heatmap.innerHTML.includes(expected));
 e.stage.value='7';e.stage.events.input();assert.equal(e.query.value,0);
 assert.equal(e.noAttention.hidden,true);
 assert.match(e.rawLink.href,/local-seed-17/);
});
test('all three language dictionaries are complete and Bigram has no attention',async()=>{
 const {elements:e,context:c}=await setup();
 for(const language of ['zh','en','ja']){
  vm.runInContext(`setLanguage('${language}')`,c);
  assert.equal(vm.runInContext('document.documentElement.lang',c),language);
  assert.equal(vm.runInContext(`Object.keys(translations.ja).filter(k=>!(k in translations['${language}'])).length`,c),0);
 }
 e.variant.value='bigram';await e.variant.events.change();
 assert.equal(e.attentionContent.hidden,true);assert.equal(e.noAttention.hidden,false);
 assert.match(e.probabilities.innerHTML,/1.5%/);
});
test('all manifest payloads survive Git ignore rules',async()=>{
 const {spawnSync}=require('node:child_process');
 const manifest=JSON.parse(await fs.readFile('docs/data/manifest.json','utf8'));
 const files=manifest.runs.map(r=>`docs/data/${r.file}`);
 const result=spawnSync('git',['check-ignore','--',...files],{encoding:'utf8'});
 assert.equal(result.status,1,`Public data must not be ignored: ${result.stdout}`);
});
test('Bigram uniform initialization and CPU rerun provenance are truthful',async()=>{
 const {elements:e,context:c}=await setup();
 e.variant.value='bigram';await e.variant.events.change();
 assert.match(e.initialLabel.textContent,/一様/);
 vm.runInContext("manifest.runs.forEach(r=>r.device='cpu'); renderComparison()",c);
 assert.match(e.executionNote.textContent,/CPU/);
 assert.doesNotMatch(e.executionNote.textContent,/MPS/);
});
