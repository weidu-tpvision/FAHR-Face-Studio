import test from 'node:test';
import assert from 'node:assert/strict';
import {expressionWeights} from './static/gnm-live.js';

function weights(scores) {
  return expressionWeights(Object.entries(scores).map(([categoryName, score]) => ({categoryName, score})));
}

test('absent face scores and small baseline signals produce no motion', () => {
  const values = weights({eyeBlinkLeft:.12, mouthPucker:.14, jawOpen:.05});
  assert.deepEqual(Object.values(values), [0,0,0,0,0,0]);
});

test('each eye drives its own wink', () => {
  for (const side of ['Left','Right']) {
    const values = weights({['eyeBlink' + side]:1});
    assert.equal(values[side + ' wink'], 1);
    assert.equal(Object.values(values).filter(Boolean).length, 1);
  }
});

test('mouth and brow scores stay within the expression slider range', () => {
  const values = weights({mouthSmileLeft:1, mouthSmileRight:1, jawOpen:.5,
    mouthFrownLeft:1, mouthFrownRight:1, mouthFunnel:.45});
  assert.equal(values.Smile, 1);
  assert.equal(values.Frown, 1);
  assert.ok(values.Pucker > 0 && values.Pucker < 1);
  assert.ok(values.Surprise > 0 && values.Surprise < 1);
  assert.ok(weights({browInnerUp:1}).Surprise > 0);
});
