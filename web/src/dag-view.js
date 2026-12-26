/**
 * Lightweight interactive SVG DAG visualizer for LMFlow pipelines.
 * Supports standard forward DAG edges, cyclic back_edges loops, route nodes, and skipped-branch highlighting.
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
  if (!dag || !Array.isArray(dag.nodes) || !dag.nodes.length) {
    container.innerHTML = "";
    return;
  }
  const {
    activeNodeId = null,
    doneIds = new Set(),
    skippedIds = new Set(),
    timings = {},
    lang = "zh",
    cacheHit = false,
  } = state;
  const skippedSet = skippedIds instanceof Set ? skippedIds : new Set(skippedIds || []);
  const nodeMap = new Map(dag.nodes.map((n) => [n.id, n]));
  const hasBackEdge = (dag.edges || []).some((e) => e.backEdge || e.from === e.to);
  const maxX = Math.max(...dag.nodes.map((n) => n.x)) + NODE_W + 24;
  const maxY = Math.max(...dag.nodes.map((n) => n.y)) + NODE_H + (hasBackEdge ? 52 : 18);

  const edgesHtml = (dag.edges || [])
    .map((e) => {
      const a = nodeMap.get(e.from);
      const b = nodeMap.get(e.to);
      if (!a || !b) return "";
      const isSkipped = skippedSet.has(e.from) || skippedSet.has(e.to);
      const isBack = Boolean(e.backEdge || e.from === e.to);

      if (isBack) {
        const x1 = a.x + NODE_W - 20;
        const y1 = a.y + NODE_H;
        const x2 = b.x + 20;
        const y2 = b.y + NODE_H;
        const dropY = Math.max(y1, y2) + 34;
        const path = "M " + x1 + " " + y1 + " C " + (x1 + 26) + " " + dropY + ", " + (x2 - 26) + " " + dropY + ", " + x2 + " " + y2;
        const mx = (x1 + x2) / 2;
        const my = dropY + 7;
        const isActive = !isSkipped && (activeNodeId === e.to || doneIds.has(e.to));
        return (
          '<path class="dag-edge back-edge ' + (isActive ? "active" : "") + '" d="' + path + '" marker-end="url(#dagArrowBack)" />' +
          '<text class="dag-port-label back-label" x="' + mx + '" y="' + my + '" text-anchor="middle">' + escapeXml(e.port || "back_edges") + "</text>"
        );
      }

      const x1 = a.x + NODE_W;
      const y1 = a.y + NODE_H / 2;
      const x2 = b.x;
      const y2 = b.y + NODE_H / 2;
      const dx = Math.max(24, (x2 - x1) * 0.5);
      const path = "M " + x1 + " " + y1 + " C " + (x1 + dx) + " " + y1 + ", " + (x2 - dx) + " " + y2 + ", " + x2 + " " + y2;
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 - 5;
      const isActive = !isSkipped && (activeNodeId === e.to || (doneIds.has(e.from) && doneIds.has(e.to)));
      const edgeCls = isSkipped ? "skipped" : isActive ? "active" : "";
      return (
        '<path class="dag-edge ' + edgeCls + '" d="' + path + '" marker-end="url(#dagArrow)" />' +
        '<text class="dag-port-label ' + (isSkipped ? "skipped" : "") + '" x="' + mx + '" y="' + my + '" text-anchor="middle">' + escapeXml(e.port) + "</text>"
      );
    })
    .join("");

  const nodesHtml = dag.nodes
    .map((n) => {
      const isSkipped = skippedSet.has(n.id);
      const isRunning = !isSkipped && activeNodeId === n.id;
      const isDone = !isSkipped && doneIds.has(n.id);
      const ms = timings[n.id];
      const cls = [
        "dag-node",
        "kind-" + (n.kind || "kernel"),
        isRunning ? "running" : "",
        isDone ? "done" : "",
        isSkipped ? "skipped" : "",
      ]
        .filter(Boolean)
        .join(" ");
      const title = lang === "en" ? n.titleEn || n.title : n.title;
      const msText = isSkipped
        ? lang === "en" ? "SKIP" : "跳过"
        : ms === 0 && cacheHit && (n.id === "pre" || n.id === "onnx")
        ? "cached"
        : typeof ms === "number"
        ? ms.toFixed(1) + " ms"
        : n.kind === "onnx"
        ? "AI"
        : n.kind === "route"
        ? "ROUTE"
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
    '<marker id="dagArrowBack" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">' +
    '<path d="M 0 1 L 10 5 L 0 9 z" fill="rgba(34,211,238,0.85)" />' +
    "</marker>" +
    "</defs>" +
    edgesHtml +
    nodesHtml +
    "</svg>";
}
