// MediaPipe Holistic Pose (upper-body) & Hand skeletal connections for 30 FPS canvas rendering

export const POSE_CONNECTIONS = [
  // Shoulders & Torso
  [11, 12],
  [11, 23],
  [12, 24],
  [23, 24],
  // Left Arm
  [11, 13],
  [13, 15],
  [15, 17],
  [15, 19],
  [15, 21],
  // Right Arm
  [12, 14],
  [14, 16],
  [16, 18],
  [16, 20],
  [16, 22],
  // Head anchor
  [0, 11],
  [0, 12],
];

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [9, 13], [13, 14], [14, 15], [15, 16],// Ring
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20], // Pinky & Palm
];

export function drawHolisticSkeleton(ctx, landmarks, width, height) {
  ctx.clearRect(0, 0, width, height);
  if (!landmarks) return;

  const { pose = [], left_hand = [], right_hand = [] } = landmarks;

  // Draw Upper-Body Pose
  if (pose.length > 0) {
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "rgba(56, 189, 248, 0.85)"; // cyan-400
    for (const [a, b] of POSE_CONNECTIONS) {
      const p1 = pose[a];
      const p2 = pose[b];
      if (!p1 || !p2) continue;
      if ((p1[2] ?? 1) < 0.35 || (p2[2] ?? 1) < 0.35) continue;
      ctx.beginPath();
      ctx.moveTo(p1[0] * width, p1[1] * height);
      ctx.lineTo(p2[0] * width, p2[1] * height);
      ctx.stroke();
    }

    ctx.fillStyle = "#38bdf8";
    for (let i = 0; i <= 24 && i < pose.length; i++) {
      const p = pose[i];
      if (!p || (p[2] ?? 1) < 0.35) continue;
      ctx.beginPath();
      ctx.arc(p[0] * width, p[1] * height, 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const drawHand = (pts, strokeColor, jointColor) => {
    if (!pts || pts.length === 0) return;
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = strokeColor;
    for (const [a, b] of HAND_CONNECTIONS) {
      const p1 = pts[a];
      const p2 = pts[b];
      if (!p1 || !p2) continue;
      ctx.beginPath();
      ctx.moveTo(p1[0] * width, p1[1] * height);
      ctx.lineTo(p2[0] * width, p2[1] * height);
      ctx.stroke();
    }

    ctx.fillStyle = jointColor;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (!p) continue;
      ctx.beginPath();
      ctx.arc(p[0] * width, p[1] * height, i === 0 ? 5 : 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  };

  // Left hand: emerald, Right hand: amber
  drawHand(left_hand, "rgba(52, 211, 153, 0.92)", "#6ee7b7");
  drawHand(right_hand, "rgba(251, 191, 36, 0.92)", "#fde68a");
}
