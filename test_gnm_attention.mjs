import test from 'node:test';
import assert from 'node:assert/strict';
import {visibleSamples} from './static/gnm-attention.js';

const camera = [[1,0,0],[0,1,0],[0,0,1]];
const identity = [[1,0,0],[0,1,0]];

test('camera projection precedes the aligned crop and preserves top-left origin', () => {
  const mesh = {camera:[[4,0,2],[0,6,3],[0,0,1]], vertices:[1,2,2],
                triangles:[], face_vertices:[0]};
  const [p] = visibleSamples(mesh, [[0,.05,0],[-.125,0,1]]);
  assert.equal(p.u,.45);
  assert.equal(p.v,.5);
});

test('rejects points outside crop, behind camera and outside the face region', () => {
  const mesh = {camera, triangles:[], face_vertices:[0,1,2,3],
                vertices:[0,0,1, 1,0,1, 0,-1,1, 0,0,-1, .5,.5,1]};
  assert.deepEqual(visibleSamples(mesh,identity).map(p=>p.index),[0]);
});

test('only the nearest surface is colored, independent of triangle winding', () => {
  const vertices = [0,0,1, 1,0,1, 0,1,1, .5,.5,2, .125,.125,.5];
  for (const triangles of [[0,1,2],[2,1,0]]) {
    const mesh = {camera, vertices, triangles, face_vertices:[0,3,4]};
    assert.deepEqual(visibleSamples(mesh,identity).map(p=>p.index),[0,4]);
  }
});
