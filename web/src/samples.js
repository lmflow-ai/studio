/**
 * Built-in offline studio sample images rendered onto Canvas.
 * Designed with rich detail and clear foreground/background separation so
 * Pixelate, Cartoonize, Matting, and Hair Silhouette all look great immediately.
 */

export const SAMPLE_DEFS = [
  {
    id: "portrait",
    title: "逆光人像",
    titleEn: "Portrait",
    shortLabel: "人像",
    shortLabelEn: "Portrait",
    subtitle: "适合抠像 / 景深 / 剪影",
    subtitleEn: "Ideal for matting, depth bokeh & silhouette",
    draw(ctx, w, h) {
      // Soft studio backdrop gradient
      const bg = ctx.createLinearGradient(0, 0, w, h);
      bg.addColorStop(0, "#1e293b");
      bg.addColorStop(0.55, "#334155");
      bg.addColorStop(1, "#0f172a");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      // Warm rim halo behind subject
      const halo = ctx.createRadialGradient(w * 0.5, h * 0.42, 20, w * 0.5, h * 0.42, h * 0.46);
      halo.addColorStop(0, "rgba(251, 191, 36, 0.32)");
      halo.addColorStop(0.55, "rgba(99, 102, 241, 0.16)");
      halo.addColorStop(1, "rgba(15, 23, 42, 0)");
      ctx.fillStyle = halo;
      ctx.fillRect(0, 0, w, h);

      // Shoulders / jacket
      const coat = ctx.createLinearGradient(w * 0.28, h * 0.62, w * 0.72, h);
      coat.addColorStop(0, "#4338ca");
      coat.addColorStop(0.5, "#312e81");
      coat.addColorStop(1, "#1e1b4b");
      ctx.fillStyle = coat;
      ctx.beginPath();
      ctx.moveTo(w * 0.18, h);
      ctx.quadraticCurveTo(w * 0.24, h * 0.68, w * 0.42, h * 0.63);
      ctx.lineTo(w * 0.58, h * 0.63);
      ctx.quadraticCurveTo(w * 0.76, h * 0.68, w * 0.82, h);
      ctx.closePath();
      ctx.fill();

      // Collar highlight
      ctx.fillStyle = "#e2e8f0";
      ctx.beginPath();
      ctx.moveTo(w * 0.43, h * 0.63);
      ctx.lineTo(w * 0.5, h * 0.75);
      ctx.lineTo(w * 0.57, h * 0.63);
      ctx.closePath();
      ctx.fill();

      // Neck
      ctx.fillStyle = "#eab696";
      ctx.beginPath();
      ctx.roundRect(w * 0.455, h * 0.51, w * 0.09, h * 0.16, 18);
      ctx.fill();

      // Back hair silhouette + flowing hair strands
      ctx.fillStyle = "#1c1917";
      ctx.beginPath();
      ctx.ellipse(w * 0.5, h * 0.37, w * 0.155, h * 0.21, 0, 0, Math.PI * 2);
      ctx.fill();

      // Flowing wavy locks on left/right (good visual cue for hair matting)
      ctx.strokeStyle = "#292524";
      ctx.lineCap = "round";
      for (let i = 0; i < 14; i++) {
        const side = i % 2 === 0 ? -1 : 1;
        const k = Math.floor(i / 2);
        ctx.lineWidth = 5 - (k % 3);
        ctx.beginPath();
        const sx = w * (0.5 + side * (0.1 + k * 0.014));
        const sy = h * (0.28 + k * 0.025);
        ctx.moveTo(sx, sy);
        ctx.bezierCurveTo(
          sx + side * 34,
          sy + 48,
          sx + side * (12 + k * 5),
          sy + 115,
          sx + side * (26 + k * 7),
          sy + 170
        );
        ctx.stroke();
      }

      // Face
      const skin = ctx.createRadialGradient(w * 0.47, h * 0.36, 12, w * 0.5, h * 0.39, w * 0.14);
      skin.addColorStop(0, "#fde2cf");
      skin.addColorStop(0.7, "#f0b894");
      skin.addColorStop(1, "#d9936a");
      ctx.fillStyle = skin;
      ctx.beginPath();
      ctx.ellipse(w * 0.5, h * 0.39, w * 0.112, h * 0.165, 0, 0, Math.PI * 2);
      ctx.fill();

      // Front bangs
      ctx.fillStyle = "#1c1917";
      ctx.beginPath();
      ctx.moveTo(w * 0.38, h * 0.35);
      ctx.quadraticCurveTo(w * 0.42, h * 0.21, w * 0.52, h * 0.22);
      ctx.quadraticCurveTo(w * 0.62, h * 0.23, w * 0.62, h * 0.38);
      ctx.quadraticCurveTo(w * 0.57, h * 0.28, w * 0.51, h * 0.29);
      ctx.quadraticCurveTo(w * 0.45, h * 0.28, w * 0.38, h * 0.35);
      ctx.closePath();
      ctx.fill();

      // Stylized eyes, brows, subtle smile
      ctx.fillStyle = "#1e293b";
      ctx.beginPath();
      ctx.ellipse(w * 0.458, h * 0.395, 7, 5, 0, 0, Math.PI * 2);
      ctx.ellipse(w * 0.542, h * 0.395, 7, 5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(w * 0.461, h * 0.392, 2.2, 0, Math.PI * 2);
      ctx.arc(w * 0.545, h * 0.392, 2.2, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "#9a5543";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(w * 0.5, h * 0.455, 16, 0.2, Math.PI - 0.2);
      ctx.stroke();

      // Subtle rim light around hair/shoulders
      ctx.strokeStyle = "rgba(253, 224, 71, 0.48)";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(w * 0.5, h * 0.37, w * 0.155, -Math.PI * 0.85, -Math.PI * 0.15);
      ctx.stroke();
    },
  },
  {
    id: "cat",
    title: "复古橘猫",
    titleEn: "Ginger Cat",
    shortLabel: "橘猫",
    shortLabelEn: "Cat",
    subtitle: "适合超分 / 卡通化 / 抠像",
    subtitleEn: "Ideal for super-res, cartoonize & matting",
    draw(ctx, w, h) {
      // Soft studio pastel teal backdrop
      const bg = ctx.createLinearGradient(0, 0, 0, h);
      bg.addColorStop(0, "#0f766e");
      bg.addColorStop(1, "#134e4a");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      // Subtle studio vignette
      const glow = ctx.createRadialGradient(w * 0.5, h * 0.48, 40, w * 0.5, h * 0.48, w * 0.55);
      glow.addColorStop(0, "rgba(254, 240, 138, 0.24)");
      glow.addColorStop(1, "rgba(15, 23, 42, 0.35)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, w, h);

      // Cat body
      const fur = ctx.createLinearGradient(w * 0.3, h * 0.3, w * 0.7, h * 0.95);
      fur.addColorStop(0, "#fb923c");
      fur.addColorStop(0.55, "#ea580c");
      fur.addColorStop(1, "#c2410c");
      ctx.fillStyle = fur;
      ctx.beginPath();
      ctx.ellipse(w * 0.5, h * 0.82, w * 0.22, h * 0.28, 0, 0, Math.PI * 2);
      ctx.fill();

      // Cream chest patch
      ctx.fillStyle = "#ffedd5";
      ctx.beginPath();
      ctx.ellipse(w * 0.5, h * 0.78, w * 0.11, h * 0.17, 0, 0, Math.PI * 2);
      ctx.fill();

      // Ears
      ctx.fillStyle = "#ea580c";
      ctx.beginPath();
      ctx.moveTo(w * 0.34, h * 0.42);
      ctx.lineTo(w * 0.31, h * 0.16);
      ctx.lineTo(w * 0.45, h * 0.28);
      ctx.closePath();
      ctx.fill();

      ctx.beginPath();
      ctx.moveTo(w * 0.66, h * 0.42);
      ctx.lineTo(w * 0.69, h * 0.16);
      ctx.lineTo(w * 0.55, h * 0.28);
      ctx.closePath();
      ctx.fill();

      // Inner pink ears
      ctx.fillStyle = "#fda4af";
      ctx.beginPath();
      ctx.moveTo(w * 0.355, h * 0.38);
      ctx.lineTo(w * 0.335, h * 0.22);
      ctx.lineTo(w * 0.43, h * 0.3);
      ctx.closePath();
      ctx.fill();

      ctx.beginPath();
      ctx.moveTo(w * 0.645, h * 0.38);
      ctx.lineTo(w * 0.665, h * 0.22);
      ctx.lineTo(w * 0.57, h * 0.3);
      ctx.closePath();
      ctx.fill();

      // Head
      ctx.fillStyle = fur;
      ctx.beginPath();
      ctx.ellipse(w * 0.5, h * 0.45, w * 0.19, h * 0.2, 0, 0, Math.PI * 2);
      ctx.fill();

      // Forehead tabby stripes
      ctx.strokeStyle = "#9a3412";
      ctx.lineWidth = 7;
      ctx.lineCap = "round";
      [-0.04, 0, 0.04].forEach((dx, idx) => {
        ctx.beginPath();
        ctx.moveTo(w * (0.5 + dx), h * (0.28 + Math.abs(idx - 1) * 0.015));
        ctx.lineTo(w * (0.5 + dx * 0.7), h * 0.36);
        ctx.stroke();
      });

      // Muzzle
      ctx.fillStyle = "#fff7ed";
      ctx.beginPath();
      ctx.ellipse(w * 0.46, h * 0.52, w * 0.055, h * 0.048, 0, 0, Math.PI * 2);
      ctx.ellipse(w * 0.54, h * 0.52, w * 0.055, h * 0.048, 0, 0, Math.PI * 2);
      ctx.fill();

      // Bright green eyes
      ctx.fillStyle = "#bef264";
      ctx.beginPath();
      ctx.ellipse(w * 0.425, h * 0.44, 22, 18, 0, 0, Math.PI * 2);
      ctx.ellipse(w * 0.575, h * 0.44, 22, 18, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#090b10";
      ctx.beginPath();
      ctx.ellipse(w * 0.425, h * 0.44, 7, 15, 0, 0, Math.PI * 2);
      ctx.ellipse(w * 0.575, h * 0.44, 7, 15, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(w * 0.434, h * 0.428, 4.5, 0, Math.PI * 2);
      ctx.arc(w * 0.584, h * 0.428, 4.5, 0, Math.PI * 2);
      ctx.fill();

      // Nose
      ctx.fillStyle = "#fb7185";
      ctx.beginPath();
      ctx.moveTo(w * 0.485, h * 0.49);
      ctx.lineTo(w * 0.515, h * 0.49);
      ctx.lineTo(w * 0.5, h * 0.515);
      ctx.closePath();
      ctx.fill();

      // Whiskers
      ctx.strokeStyle = "#fff7ed";
      ctx.lineWidth = 2.5;
      [-1, 1].forEach((side) => {
        for (let k = -1; k <= 1; k++) {
          ctx.beginPath();
          ctx.moveTo(w * (0.5 + side * 0.08), h * (0.52 + k * 0.02));
          ctx.lineTo(w * (0.5 + side * 0.25), h * (0.5 + k * 0.045));
          ctx.stroke();
        }
      });

      // Red collar + gold bell
      ctx.strokeStyle = "#e11d48";
      ctx.lineWidth = 14;
      ctx.beginPath();
      ctx.arc(w * 0.5, h * 0.48, w * 0.16, 0.65, Math.PI - 0.65);
      ctx.stroke();
      ctx.fillStyle = "#facc15";
      ctx.beginPath();
      ctx.arc(w * 0.5, h * 0.68, 13, 0, Math.PI * 2);
      ctx.fill();
    },
  },
  {
    id: "cyberpunk",
    title: "赛博霓虹城",
    titleEn: "Cyber City",
    shortLabel: "赛博",
    shortLabelEn: "Cyber",
    subtitle: "适合像素化 / 卡通化",
    subtitleEn: "Ideal for pixel art & cel cartoon",
    draw(ctx, w, h) {
      // Sunset-to-night cyber sky
      const sky = ctx.createLinearGradient(0, 0, 0, h * 0.75);
      sky.addColorStop(0, "#0b0720");
      sky.addColorStop(0.45, "#3b0764");
      sky.addColorStop(0.8, "#be185d");
      sky.addColorStop(1, "#fb923c");
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, w, h);

      // Retro synthwave sun with horizontal stripes
      const sunY = h * 0.44;
      const sunR = h * 0.24;
      const sunGrad = ctx.createLinearGradient(0, sunY - sunR, 0, sunY + sunR);
      sunGrad.addColorStop(0, "#fef08a");
      sunGrad.addColorStop(0.5, "#fb7185");
      sunGrad.addColorStop(1, "#c026d3");
      ctx.fillStyle = sunGrad;
      ctx.beginPath();
      ctx.arc(w * 0.5, sunY, sunR, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = "#3b0764";
      for (let i = 0; i < 6; i++) {
        const y = sunY + 12 + i * 18;
        ctx.fillRect(w * 0.5 - sunR, y, sunR * 2, 3 + i * 1.4);
      }

      // Skyline silhouettes
      const towers = [
        [0.02, 0.34, 0.11], [0.12, 0.25, 0.1], [0.21, 0.42, 0.09],
        [0.68, 0.38, 0.09], [0.76, 0.22, 0.11], [0.86, 0.32, 0.13],
      ];
      towers.forEach(([rx, ry, rw], idx) => {
        ctx.fillStyle = idx % 2 === 0 ? "#0f172a" : "#1e1b4b";
        ctx.fillRect(w * rx, h * ry, w * rw, h * (0.72 - ry));
        // Neon windows
        ctx.fillStyle = idx % 2 === 0 ? "#22d3ee" : "#f472b6";
        for (let wy = h * ry + 14; wy < h * 0.68; wy += 16) {
          for (let wx = w * rx + 10; wx < w * (rx + rw) - 10; wx += 14) {
            if ((Math.floor(wx + wy) + idx) % 3 !== 0) {
              ctx.fillRect(wx, wy, 7, 8);
            }
          }
        }
      });

      // Perspective neon grid ground
      ctx.fillStyle = "#09071a";
      ctx.fillRect(0, h * 0.68, w, h * 0.32);
      ctx.strokeStyle = "rgba(34, 211, 238, 0.65)";
      ctx.lineWidth = 1.6;
      for (let i = -8; i <= 8; i++) {
        ctx.beginPath();
        ctx.moveTo(w * 0.5 + i * 32, h * 0.68);
        ctx.lineTo(w * 0.5 + i * 155, h);
        ctx.stroke();
      }
      for (let r = 0; r < 7; r++) {
        const y = h * 0.68 + Math.pow(r / 6, 1.8) * h * 0.32;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }
    },
  },
  {
    id: "botanical",
    title: "静物盆栽",
    titleEn: "Botanical",
    shortLabel: "盆栽",
    shortLabelEn: "Plant",
    subtitle: "全场景通用素材",
    subtitleEn: "All-purpose still life",
    draw(ctx, w, h) {
      // Warm cream backdrop
      const bg = ctx.createLinearGradient(0, 0, w, h);
      bg.addColorStop(0, "#fef3c7");
      bg.addColorStop(1, "#fde68a");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      // Subtle table shadow
      ctx.fillStyle = "rgba(180, 83, 9, 0.16)";
      ctx.beginPath();
      ctx.ellipse(w * 0.5, h * 0.88, w * 0.24, h * 0.045, 0, 0, Math.PI * 2);
      ctx.fill();

      // Leaves fan
      const leaves = [
        [-0.36, -0.5, 0.12, 0.25, "#15803d"],
        [0.36, -0.48, 0.12, 0.25, "#166534"],
        [-0.2, -0.68, 0.11, 0.27, "#16a34a"],
        [0.2, -0.66, 0.11, 0.27, "#15803d"],
        [0, -0.78, 0.12, 0.28, "#22c55e"],
      ];
      leaves.forEach(([ang, dy, rx, ry, col]) => {
        ctx.save();
        ctx.translate(w * 0.5, h * 0.58);
        ctx.rotate(ang);
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.ellipse(0, h * dy * 0.55, w * rx, h * ry, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "rgba(255,255,255,0.28)";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(0, h * dy * 0.92);
        ctx.stroke();
        ctx.restore();
      });

      // Terracotta pot
      const pot = ctx.createLinearGradient(w * 0.34, h * 0.58, w * 0.66, h * 0.88);
      pot.addColorStop(0, "#ea580c");
      pot.addColorStop(0.55, "#c2410c");
      pot.addColorStop(1, "#9a3412");
      ctx.fillStyle = pot;
      ctx.beginPath();
      ctx.moveTo(w * 0.35, h * 0.6);
      ctx.lineTo(w * 0.65, h * 0.6);
      ctx.lineTo(w * 0.59, h * 0.87);
      ctx.lineTo(w * 0.41, h * 0.87);
      ctx.closePath();
      ctx.fill();

      // Pot rim
      ctx.fillStyle = "#fb923c";
      ctx.beginPath();
      ctx.roundRect(w * 0.33, h * 0.555, w * 0.34, h * 0.06, 10);
      ctx.fill();

      // Decorative coral flower
      const fx = w * 0.59;
      const fy = h * 0.36;
      ctx.fillStyle = "#f43f5e";
      for (let i = 0; i < 6; i++) {
        const a = (i * Math.PI) / 3;
        ctx.beginPath();
        ctx.arc(fx + Math.cos(a) * 18, fy + Math.sin(a) * 18, 14, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = "#fde047";
      ctx.beginPath();
      ctx.arc(fx, fy, 11, 0, Math.PI * 2);
      ctx.fill();
    },
  },
];

const cache = new Map();

const thumbUrlCache = new Map();

export function renderSampleCanvas(sampleId, width = 768, height = 576) {
  const key = sampleId + ":" + width + "x" + height;
  if (cache.has(key)) return cache.get(key);
  const def = SAMPLE_DEFS.find((s) => s.id === sampleId) ?? SAMPLE_DEFS[0];
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  def.draw(ctx, width, height);
  cache.set(key, canvas);
  return canvas;
}

export function getSampleThumbUrl(sampleId) {
  if (thumbUrlCache.has(sampleId)) return thumbUrlCache.get(sampleId);
  const def = SAMPLE_DEFS.find((s) => s.id === sampleId) ?? SAMPLE_DEFS[0];
  const canvas = document.createElement("canvas");
  canvas.width = 280;
  canvas.height = 210;
  const ctx = canvas.getContext("2d");
  def.draw(ctx, 280, 210);
  const url = canvas.toDataURL("image/png");
  canvas.width = 0;
  canvas.height = 0;
  thumbUrlCache.set(sampleId, url);
  return url;
}
