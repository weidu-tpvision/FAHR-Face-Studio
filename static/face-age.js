// Keep comparisons attached to detections. Face indices only identify people within one analysis.
export function initializeAges(faces, sample = false) {
  faces.forEach((face, index) => {
    face.chronological_age = sample && index === 0 ? 42 : null;
  });
}

export function setAge(face, age) {
  face.chronological_age = Number.isFinite(age) && age >= 1 && age <= 120 ? age : null;
}

export function ageDifference(predicted, actual, decimals = 1) {
  if (actual == null) return null;
  return Number((predicted - actual).toFixed(decimals)) || 0;
}

export function buildReport(analysis) {
  return {
    timestamp: new Date().toISOString(),
    image_width: analysis.image_width,
    image_height: analysis.image_height,
    num_faces_detected: analysis.num_faces_detected,
    faces: analysis.faces.map(f => ({
      face_id: f.face_id,
      detector_backend: f.detector_backend || analysis.detector_backend,
      bbox: f.bbox,
      confidence: f.confidence,
      alignment_angle_deg: f.alignment_angle_deg,
      interocular_px: f.interocular_px,
      landmarks: f.landmarks,
      predicted_age: f.predicted_age,
      chronological_age: f.chronological_age ?? null,
      age_gap: ageDifference(f.predicted_age, f.chronological_age, 2),
      regional_attribution: f.regional_attribution,
      attention_grid_7x7: f.attention_grid_7x7,
    })),
  };
}
