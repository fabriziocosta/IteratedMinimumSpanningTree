import test from 'node:test'
import assert from 'node:assert/strict'
import { makePath, pathMatches, pathBounds, movePathHandle, pathHandle, pathProgress } from '../src/mapPath.ts'

const a={x:0,y:0}, b={x:10,y:0}
test('corridor includes endpoint caps and sorts by projected position, not distance',()=>{
 const points=[{id:'far',x:4,y:2},{id:'late',x:9,y:0},{id:'early',x:1,y:.2},{id:'cap',x:-.5,y:0},{id:'outside',x:5,y:2.1}]
 assert.deepEqual(pathMatches(points,[a,b],.5).map(m=>m.point.id),['cap','early','late'])
 assert.deepEqual(pathMatches(points,[a,b],2).map(m=>m.point.id),['cap','early','far','late'])
 assert.deepEqual(pathMatches(points,[b,a],2).map(m=>m.point.id),['late','far','early','cap'])
 assert.deepEqual(pathBounds([a,b],2),{xmin:-2,xmax:12,ymin:-2,ymax:2})
})
test('arch endpoints, curvature and freehand projection',()=>{
 const arch=makePath('arc',[a,b])
 assert.deepEqual(arch[0],a);assert.deepEqual(arch.at(-1),b);assert.ok(arch[24].y>3)
 assert.equal(pathMatches([{id:'bow',...arch[24]}],arch,.01).length,1)
 const elbow=[a,{x:0,y:10},{x:10,y:10}]
 assert.deepEqual(pathMatches([{id:'b',x:8,y:10},{id:'a',x:0,y:9}],elbow,.1).map(m=>m.point.id),['a','b'])
 assert.deepEqual(pathMatches([{id:'a',x:0,y:0}],[a,a],1),[])
 const long=Array.from({length:1000},(_,i)=>({x:i,y:Math.sin(i)}))
 const reduced=makePath('freehand',long);assert.equal(reduced.length,160);assert.deepEqual(reduced.at(-1),long.at(-1))
})

test('arch midpoint is on the curve and remains independent of endpoints',()=>{
 const original={runId:'r',shape:'arc',span:12,points:makePath('arc',[a,b])}
 const middle={x:4,y:-3}
 const bent=movePathHandle(original,'midpoint',middle)
 assert.deepEqual(pathHandle(bent,'midpoint'),middle)
 assert.deepEqual(pathHandle(bent,'start'),a)
 assert.deepEqual(pathHandle(bent,'end'),b)
 const shifted=movePathHandle(bent,'end',{x:9,y:4})
 assert.deepEqual(pathHandle(shifted,'midpoint'),middle)
 assert.deepEqual(pathHandle(shifted,'start'),a)
 assert.deepEqual(pathHandle(shifted,'end'),{x:9,y:4})
 const line={runId:'r',shape:'line',span:12,points:[a,b]}
 assert.deepEqual(movePathHandle(line,'start',{x:1,y:2}).points,[{x:1,y:2},b])
 assert.equal(pathHandle(line,'midpoint'),undefined)
})

test('displayed sequence spans 0–100 even when matches do not reach the drawn endpoints',()=>{
 const matches=[{along:.13},{along:.24},{along:.46},{along:.68}]
 assert.deepEqual(matches.map((_,i)=>pathProgress(matches,i)),[0,20,60,100])
 assert.deepEqual([0,1,2].map(i=>pathProgress([{along:.5},{along:.5},{along:.5}],i)),[0,50,100])
 assert.equal(pathProgress([{along:.5}],0),100)
})
