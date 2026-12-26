/**
 * Lightweight interactive SVG DAG visualizer for LMFlow pipelines.
 */

const NODE_W = 136;
const NODE_H = 48;

function escapeXml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function renderDagSvg(container, dag, state = {}) {
  const { activeNodeId = null, doneIds = new Set(), timings = {}, lang = "zh", cacheHit = false } = state;
  const nodeMap = new Map(dag.nodes.map((n) => [n.id, n]));
  const maxX = Math.max(...dag.nodes.map((n) => n.x)) + NODE_W + 24;
  const maxY = Math.max(...dag.nodes.map((n) => n.y)) + NODE_H + 18;

  const edgesHtml = dag.edges
    .map((e) => {
      const a = nodeMap.get(e.from);
      const b = nodeMap.get(e.to);
      if (!a || !b) return "";
      const x1 = a.x + NODE_W;
      const y1 = a.y + NODE_H / 2;
      const x2 = b.x;
      const y2 = b.y + NODE_H / 2;
      const dx = Math.max(24, (x2 - x1) * 0.5);
      const path = "M " + x1 + " " + y1 + " C " + (x1 + dx) + " " + y1 + ", " + (x2 - dx) + " " + y2 + ", " + x2 + " " + y2;
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 - 5;
      const isActive = activeNodeId === e.to || (doneIds.has(e.from) && doneIds.has(e.to));
      return (
        '<path class="dag-edge ' + (isActive ? "active" : "") + '" d="' + path + '" marker-end="url(#dagArrow)" />' +
        '<text class="dag-port-label" x="' + mx + '" y="' + my + '" text-anchor="middle">' + escapeXml(e.port) + "</text>"
      );
    })
    .join("");

  const nodesHtml = dag.nodes
    .map((n) => {
      const isRunning = activeNodeId === n.id;
      const isDone = doneIds.has(n.id);
      const ms = timings[n.id];
      const cls = [
        "dag-node",
        "kind-" + n.kind,
        isRunning ? "running" : "",
        isDone ? "done" : "",
      ]
        .filter(Boolean)
        .join(" ");
      const title = lang === "en" ? n.titleEn || n.title : n.title;
      const msText =
        ms === 0 && cacheHit && (n.id === "pre" || n.id === "onnx")
          ? "cached"
          : typeof ms === "number"
          ? ms.toFixed(1) + " ms"
          : n.kind === "onnx"
          ? "AI"
          : "";
      return (
        '<g class="' + cls + '" transform="translate(' + n.x + "," + n.y + ')">' +
        '<rect class="dag-node-rect" width="' + NODE_W + '" height="' + NODE_H + '" rx="9" />' +
        '<text class="dag-node-title" x="10" y="19">' + escapeXml(title) + "</text>" +
        '<text class="dag-node-kernel" x="10" y="36">' + escapeXml(n.kernel) + "</text>" +
        (msText
          ? '<text class="dag-node-badge" x="' + (NODE_W - 8) + '" y="17" text-anchor="end">' + escapeXml(msText) + "</text>"
          : "") +
        "</g>"
      );
    })
    .join("");

  container.innerHTML =
    '<svg class="dag-svg" viewBox="0 0 ' + maxX + " " + maxY + '" preserveAspectRatio="xMidYMid meet">' +
    "<defs>" +
    '<marker id="dagArrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">' +
    '<path d="M 0 1 L 10 5 L 0 9 z" fill="rgba(148,163,184,0.6)" />' +
    "</marker>" +
    "</defs>" +
    edgesHtml +
    nodesHtml +
    "</svg>";
}
