import test from 'node:test';
import assert from 'node:assert/strict';
import {initializeAges, setAge, ageDifference, buildReport} from './static/face-age.js';

test('sample age is confined to the first face and cleared for new photos', () => {
  const faces = [{}, {}];
  initializeAges(faces, true);
  assert.deepEqual(faces.map(f => f.chronological_age), [42, null]);
  initializeAges(faces);
  assert.deepEqual(faces.map(f => f.chronological_age), [null, null]);
});

test('export compares each detection separately, preserving unentered ages', () => {
  const faces = [41.38, 21.01, 33].map((predicted_age, face_id) => ({predicted_age, face_id}));
  initializeAges(faces);
  setAge(faces[1], 20);
  setAge(faces[0], 42);
  const report = buildReport({faces, num_faces_detected: faces.length});
  assert.deepEqual(report.faces.map(f => [f.face_id, f.chronological_age, f.age_gap]),
    [[0, 42, -0.62], [1, 20, 1.01], [2, null, null]]);
  for (const age of [NaN, 0, -1, 121]) {
    setAge(faces[1], age);
    assert.equal(buildReport({faces}).faces[1].age_gap, null);
  }
  assert.equal(faces[0].chronological_age, 42);
});

test('round comparison for display without a negative zero', () => {
  assert.equal(ageDifference(41.99, 42), 0);
  assert.equal(ageDifference(41.99, 42, 2), -0.01);
  assert.equal(ageDifference(41.99, null), null);
});
