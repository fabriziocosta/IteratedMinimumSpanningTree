import test from 'node:test'
import assert from 'node:assert/strict'
import { pickVisibleMarker } from '../src/mapPicking.ts'
const axis={d2p:x=>x*10}
const trace=(extra={})=>({type:'scattergl',x:[1,2],y:[1,2],customdata:['a','b'],marker:{size:6},...extra})
test('hit test uses visible marker extent and pixel tolerance, not arbitrary map distance',()=>{
 assert.equal(pickVisibleMarker([trace()],axis,axis,15,10,4).id,'a')
 assert.equal(pickVisibleMarker([trace()],axis,axis,18,10,4),null)
 assert.equal(pickVisibleMarker([trace({marker:{size:[6,18]}})],axis,axis,29,20,4).id,'b')
})
test('hidden classes, transparent markers and inspection rings are not pickable',()=>{
 assert.equal(pickVisibleMarker([trace({visible:false}),trace({meta:'map-highlight'}),trace({marker:{opacity:0}})],axis,axis,10,10,4),null)
 assert.equal(pickVisibleMarker([trace({visible:'legendonly'}),trace({marker:{opacity:[0,1]}})],axis,axis,20,20,4).id,'b')
})
