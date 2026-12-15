/**
 * ChiralGraph-RAG Interactive Web Application
 * Client-side orchestration connecting UI to FastAPI backend and 3Dmol.js.
 * Theme: Brick Red & Clean White
 */

// Force-neutralize 3Dmol scroll-wheel zoom at the prototype level immediately
if (typeof $3Dmol !== 'undefined' && $3Dmol.GLViewer && $3Dmol.GLViewer.prototype) {
  $3Dmol.GLViewer.prototype._handleMouseScroll = function(e) {
    if (e) {
      if (e.stopPropagation) e.stopPropagation();
      if (e.preventDefault) e.preventDefault();
    }
    return false;
  };
}

// Global State
let currentPreset = 'thalidomide';  // replaced by the selected preset's key
let currentChirality = 'S';
let viewer3d = null;
let viewerStyle = 'stick';
let currentMolBlock = null;
let currentZoomPercent = 100;
let viewerBg = 'dark';

// Presets are loaded from /api/v1/presets: one per benchmark drug (queries from the benchmark dataset,
// isomeric SMILES from the knowledge graph).
let PRESETS = {};

async function loadPresets() {
  const res = await fetch('/api/v1/presets');
  if (!res.ok) throw new Error(`presets HTTP ${res.status}`);
  const list = await res.json();
  PRESETS = {};
  list.forEach(p => { PRESETS[p.key] = p; });
  const box = document.getElementById('preset-chips');
  if (box) {
    box.innerHTML = list.map(p => `
      <button class="preset-chip" id="preset-${escapeHtml(p.key)}" onclick="selectPreset('${escapeHtml(p.key)}')">
        <strong>${escapeHtml(p.drugName)}</strong> (${escapeHtml(p.targetGene)})
      </button>`).join('');
  }
  return list;
}

// --- Initialization ---
async function initApp() {
  try {
    const list = await loadPresets();
    if (list.length) selectPreset(PRESETS['thalidomide'] ? 'thalidomide' : list[0].key);
  } catch (err) {
    console.error('Could not load presets:', err);
  }
  loadBenchmarkInitial();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initApp);
} else {
  initApp();
}

// --- Tab Navigation ---
function switchTab(tabId) {
  document.querySelectorAll('.nav-tab').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));

  const btn = document.getElementById(`tab-btn-${tabId}`);
  const pane = document.getElementById(`tab-pane-${tabId}`);

  if (btn) btn.classList.add('active');
  if (pane) pane.classList.add('active');

  if (tabId === '3d') {
    if (!viewer3d) {
      init3DViewer();
    }
    setTimeout(() => {
      if (viewer3d) {
        viewer3d.resize();
        if (currentMolBlock) {
          render3DMolBlock(currentMolBlock);
        } else {
          // Re-fetch conformer for active preset
          const data = PRESETS[currentPreset];
          const smiles = currentChirality === 'S' ? data.smilesS : data.smilesR;
          load3DConformer(smiles, data.drugName, currentChirality);
        }
      }
    }, 120);
  } else if (tabId === 'kg') {
    renderKnowledgeGraph(PRESETS[currentPreset].drugName);
  }
}

// --- Preset Selection ---
function selectPreset(presetKey) {
  currentPreset = presetKey;
  currentChirality = 'S';
  const data = PRESETS[presetKey];

  document.querySelectorAll('.preset-chip').forEach(c => c.classList.remove('active'));
  const activeChip = document.getElementById(`preset-${presetKey}`);
  if (activeChip) activeChip.classList.add('active');

  const toggleBtn = document.getElementById('btn-toggle-isomer');
  if (toggleBtn) {
    toggleBtn.textContent = 'Switch to (R)-Enantiomer';
  }

  document.getElementById('query-input').value = data.queryS;
  document.getElementById('smiles-input').value = data.smilesS;

  // Run RAG and 3D preview
  runRAGQuery();
  load3DConformer(data.smilesS, data.drugName, 'S');
  renderKnowledgeGraph(data.drugName);
}

// --- Enantiomer Toggle (Switch to R / S) ---
function loadOppositeIsomer() {
  const data = PRESETS[currentPreset];
  // Flip chirality
  currentChirality = currentChirality === 'S' ? 'R' : 'S';

  const toggleBtn = document.getElementById('btn-toggle-isomer');
  if (toggleBtn) {
    toggleBtn.textContent = `Switch to (${currentChirality === 'S' ? 'R' : 'S'})-Enantiomer`;
  }

  const newSmiles = currentChirality === 'S' ? data.smilesS : data.smilesR;
  const newQuery = currentChirality === 'S' ? data.queryS : data.queryR;

  document.getElementById('smiles-input').value = newSmiles;
  document.getElementById('query-input').value = newQuery;

  // Update 3D conformer and execute RAG
  load3DConformer(newSmiles, data.drugName, currentChirality);
  runRAGQuery();
}

// --- Think-on-Graph RAG Runner ---
async function runRAGQuery() {
  const query = document.getElementById('query-input').value.trim();
  const smiles = document.getElementById('smiles-input').value.trim();
  const btnSpinner = document.getElementById('rag-btn-spinner');
  const btnText = document.getElementById('rag-btn-text');

  btnSpinner.style.display = 'inline-block';
  btnText.textContent = 'Reasoning on Graph...';

  // Update pipeline trace widgets
  const cipVal = document.getElementById('step-cip-val');
  if (cipVal) cipVal.textContent = `Resolving (${currentChirality})...`;

  try {
    const res = await fetch('/api/v1/rag/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query: query,
        smiles: smiles,
        chirality: currentChirality,
        top_k_literature: 4,
      }),
    });

    if (!res.ok) throw new Error(`API HTTP ${res.status}`);
    const data = await res.json();
    renderRAGOutput(data);

    // Update pipeline trace
    if (cipVal) cipVal.textContent = `CIP (${currentChirality}) Confirmed`;
    const guardVal = document.getElementById('step-guard-val');
    if (guardVal) guardVal.textContent = data.verification_guardrail_passed ? 'Checks passed' : 'Checks failed';
    const guardBadge = document.getElementById('guardrail-badge');
    if (guardBadge) {
      guardBadge.textContent = data.verification_guardrail_passed ? 'Evidence checks: passed' : 'Evidence checks: FAILED';
      guardBadge.className = 'badge ' + (data.verification_guardrail_passed ? 'badge-green' : 'badge-brick');
    }
  } catch (err) {
    console.error('RAG Query Failed:', err);
    document.getElementById('chiral-output').innerHTML = `
      <p style="color: var(--accent-crimson);">Error connecting to API: ${err.message}. Ensure backend is running at http://localhost:8000.</p>
    `;
  } finally {
    btnSpinner.style.display = 'none';
    btnText.textContent = 'Synthesize SAR Dossier';
  }
}

function escapeHtml(t) {
  return String(t).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

// Shows the computed guardrail result: which checks failed, what was flagged, and the retrieved
// literature with racemate chunks labelled (their values are not specific to one isomer).
function renderGuardrailHtml(dossier) {
  const passed = dossier.verification_guardrail_passed;
  const checks = dossier.guardrail_checks || {};
  const failed = Object.keys(checks).filter(k => !checks[k]);
  const flags = dossier.guardrail_flags || [];
  const lit = dossier.literature_evidence || [];
  const color = passed ? 'var(--accent-green)' : 'var(--accent-crimson)';
  const matchLabel = { exact: 'isomer-specific', racemate: 'racemate / not isomer-specific', unspecified: 'isomer unspecified', not_filtered: 'no isomer requested' };
  return `
    <div style="margin-top: 12px; font-size: 12.5px; color: ${color}; font-weight: 500;">
      <strong>Evidence checks:</strong> ${passed ? `${Object.keys(checks).length}/${Object.keys(checks).length} passed` : 'failed: ' + failed.map(escapeHtml).join(', ')}
    </div>
    ${flags.map(f => `<div style="margin-top: 6px; font-size: 12px; color: #92400E;">Note: ${escapeHtml(f)}</div>`).join('')}
    ${lit.length ? `
      <div style="margin-top: 10px; font-size: 12px; color: var(--text-muted);">
        <strong style="color: var(--text-main);">Literature retrieved:</strong>
        <ul style="margin-left: 18px; margin-top: 4px;">
          ${lit.map(e => `<li>${escapeHtml(e.title)} (PMID ${escapeHtml(e.pmid || 'n/a')}) <em>${matchLabel[e.isomer_match] || escapeHtml(e.isomer_match)}</em></li>`).join('')}
        </ul>
      </div>` : ''}
  `;
}

function renderRAGOutput(dossier) {
  const chiralBox = document.getElementById('chiral-output');
  const allLiabilities = dossier.chiral_safety_assessment.liabilities || [];
  
  // Filter for the currently evaluated enantiomer
  const currentIsomerLiabilities = allLiabilities.filter(l => l.chirality === currentChirality);
  const oppositeLiabilities = allLiabilities.filter(l => l.chirality !== currentChirality);

  let liabilitiesHtml = '';
  if (currentIsomerLiabilities.length > 0) {
    liabilitiesHtml = `
      <div style="margin-top: 14px; padding: 12px; background: var(--accent-crimson-bg); border-left: 3px solid var(--accent-crimson); border-radius: var(--radius-sm);">
        <strong style="color: var(--accent-crimson); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.5px;">Active Isomer Hazards (${currentChirality}-Enantiomer):</strong>
        ${currentIsomerLiabilities.map(l => `
          <div style="font-size: 12.5px; color: #7F1D1D; margin-top: 5px;">
            <strong>${l.isomer_name}</strong>: ${l.hazard} (${l.severity})<br>
            <span style="font-size: 12px; color: #991B1B;">Mechanism: ${l.molecular_mechanism}</span>
          </div>
        `).join('')}
      </div>
    `;
  } else {
    liabilitiesHtml = `
      <div style="margin-top: 14px; padding: 12px; background: var(--accent-green-bg); border-left: 3px solid var(--accent-green); border-radius: var(--radius-sm);">
        <strong style="color: var(--accent-green); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.5px;">Favorable Enantiomer Profile (${currentChirality}-Enantiomer):</strong>
        <div style="font-size: 12.5px; color: #065F46; margin-top: 5px;">
          No primary clinical liabilities detected for the pure <strong>(${currentChirality})</strong> enantiomer in target pocket.
          ${oppositeLiabilities.length > 0 ? `<br><span style="font-size: 12px; color: #047857;">Notice: Critical off-target liabilities (${oppositeLiabilities.map(o => o.hazard).join(', ')}) reside selectively on the opposite (${oppositeLiabilities[0].chirality}) distomer.</span>` : ''}
        </div>
      </div>
    `;
  }

  chiralBox.innerHTML = `
    <div style="font-size: 13.5px; line-height: 1.6; color: var(--text-main);">
      <p>
        <strong style="color: var(--text-main);">Evaluated Target:</strong> 
        <span class="badge badge-brick" style="font-weight: 700;">(${currentChirality})-${dossier.compound_name}</span>
      </p>
      <p style="margin-top: 8px;"><strong>Executive Summary:</strong> ${dossier.executive_summary}</p>
      ${liabilitiesHtml}
      ${renderGuardrailHtml(dossier)}
      <div style="margin-top: 12px; font-size: 12.5px; color: var(--text-muted);">
        <strong style="color: var(--text-main);">Medicinal Chemistry Recommendations:</strong>
        <ul style="margin-left: 18px; margin-top: 4px;">
          ${dossier.medicinal_chemistry_recommendations.map(r => `<li>${r}</li>`).join('')}
        </ul>
      </div>
    </div>
  `;

  // Populate Target Bindings Table with active isomer highlighted
  const tbody = document.getElementById('bindings-tbody');
  const bindings = dossier.target_affinity_breakdown || [];
  if (bindings.length === 0) {
    tbody.innerHTML = `<tr><td colspan="4" style="text-align: center; color: var(--text-dim);">No target bindings in database.</td></tr>`;
  } else {
    tbody.innerHTML = bindings.map(b => {
      const isSelected = (b.chirality === currentChirality);
      return `
        <tr style="${isSelected ? 'background: rgba(178, 58, 34, 0.04); font-weight: 500;' : ''}">
          <td>
            <strong>${b.isomer_name}</strong>
            ${isSelected ? ' <span class="badge badge-brick" style="font-size: 10px; padding: 1px 6px;">Active</span>' : ''}
          </td>
          <td><span class="badge badge-slate">${b.target_gene}</span> ${b.target_name || ''}</td>
          <td style="font-family: var(--font-mono); color: var(--accent-brick); font-weight: 600;">${b.affinity}</td>
          <td>${b.steric_clash_in_pocket ? '<span class="badge badge-amber">Steric Clash</span>' : '<span class="badge badge-green">Favorable Fit</span>'}</td>
        </tr>
      `;
    }).join('');
  }
}

// 3Dmol Camera & Zoom State
let standardZ = null;
let standardDistance = null;
let isViewerMaximized = false;

// Completely block scroll-wheel zoom at the capture phase so 3Dmol never receives wheel events,
// while leaving mousedown / mousemove completely untouched for smooth 3D drag rotation.
function disableCanvasWheelZoom() {
  const container = document.getElementById('molviewer3d');
  const wrapper = document.querySelector('.viewer-3d-wrapper');
  const card = document.getElementById('card-3d-viewer');
  const targets = [container, wrapper, card];
  if (viewer3d && viewer3d.glDOM) targets.push(viewer3d.glDOM);

  const killWheel = (e) => {
    e.stopImmediatePropagation();
    e.stopPropagation();
    e.preventDefault();
    return false;
  };

  targets.forEach(t => {
    if (!t) return;
    t.onwheel = killWheel;
    t.removeEventListener('wheel', killWheel, true);
    t.addEventListener('wheel', killWheel, { capture: true, passive: false });
  });

  if (viewer3d) {
    viewer3d._handleMouseScroll = function(e) {
      if (e) {
        if (e.stopPropagation) e.stopPropagation();
        if (e.preventDefault) e.preventDefault();
      }
      return false;
    };
  }
}

// Fullscreen / Maximize 3D Viewer Studio
function toggleMaximizeViewer() {
  const card = document.getElementById('card-3d-viewer');
  const btn = document.getElementById('btn-maximize-viewer');
  if (!card) return;

  isViewerMaximized = !isViewerMaximized;
  card.classList.toggle('maximized', isViewerMaximized);

  if (btn) {
    btn.innerHTML = isViewerMaximized ? '🗗 Minimize' : '⛶ Maximize';
    btn.title = isViewerMaximized ? 'Exit Fullscreen View (Esc)' : 'Maximize 3D View';
  }

  setTimeout(() => {
    if (viewer3d) {
      viewer3d.resize();
      viewer3d.render();
      disableCanvasWheelZoom();
    }
  }, 60);
}

// Exit maximized view with Escape key
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && isViewerMaximized) {
    toggleMaximizeViewer();
  }
});

// --- 3D Molecular Conformer Studio ---
function init3DViewer() {
  const container = document.getElementById('molviewer3d');
  if (!container || typeof $3Dmol === 'undefined' || viewer3d) return;
  try {
    // Render in high-contrast deep slate viewport for crisp 3D depth and specular highlights
    viewer3d = $3Dmol.createViewer(container, {
      backgroundColor: '#0F172A',
    });

    disableCanvasWheelZoom();

  } catch (err) {
    console.warn('3Dmol init deferred:', err);
  }
}

// Discrete Zoom Controls (Range: 50% to 150%, Step: 5%, Baseline: 100%)
function stepZoom(delta) {
  applyAbsoluteZoom(currentZoomPercent + delta);
}

function applyAbsoluteZoom(val) {
  if (!viewer3d || !viewer3d.rotationGroup) return;
  const parsed = parseInt(val, 10);
  if (isNaN(parsed)) return;
  const clamped = Math.max(50, Math.min(150, parsed));
  currentZoomPercent = clamped;

  if (standardZ === null || standardDistance === null) {
    standardZ = viewer3d.rotationGroup.position.z;
    standardDistance = Math.max(1, viewer3d.CAMERA_Z - standardZ);
  }

  // Direct distance calculation from standard baseline framing
  // Clamped strictly between 50% and 150%; 100% is standard baseline
  const scale = clamped / 100;
  const newDistance = standardDistance / scale;
  const newZ = viewer3d.CAMERA_Z - newDistance;

  if (viewer3d.adjustZoomToLimits) {
    viewer3d.rotationGroup.position.z = viewer3d.adjustZoomToLimits(newZ);
  } else {
    viewer3d.rotationGroup.position.z = newZ;
  }
  viewer3d.render();

  updateZoomUI(clamped);
}

function updateZoomUI(val) {
  const slider = document.getElementById('zoom-slider');
  if (slider) slider.value = val;
  const label = document.getElementById('zoom-label');
  if (label) label.textContent = `${val}%`;
}

function reset3DCamera() {
  if (!viewer3d) return;
  viewer3d.zoomTo({}, 200);
  setTimeout(() => {
    if (viewer3d && viewer3d.rotationGroup) {
      standardZ = viewer3d.rotationGroup.position.z;
      standardDistance = Math.max(1, viewer3d.CAMERA_Z - standardZ);
    }
    currentZoomPercent = 100;
    updateZoomUI(100);
  }, 220);
}

function setViewerStyle(style) {
  viewerStyle = style;
  document.querySelectorAll('.style-btn').forEach(b => b.classList.remove('active'));
  const activeBtn = document.getElementById(`btn-style-${style}`);
  if (activeBtn) activeBtn.classList.add('active');
  applyViewerStyle();
}

function applyViewerStyle() {
  if (!viewer3d) return;
  if (viewerStyle === 'stick') {
    viewer3d.setStyle({}, { stick: { radius: 0.18, colorscheme: 'Jmol' } });
  } else if (viewerStyle === 'sphere') {
    viewer3d.setStyle({}, { sphere: { scale: 0.32, colorscheme: 'Jmol' } });
  } else if (viewerStyle === 'line') {
    viewer3d.setStyle({}, { line: { linewidth: 2.2, colorscheme: 'Jmol' } });
  }
  viewer3d.render();
}

async function load3DConformer(smiles, drugName, chirality) {
  try {
    const res = await fetch('/api/v1/cheminformatics/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        smiles: smiles,
        generate_3d: true,
        num_conformers: 6,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    
    // Update descriptors
    document.getElementById('val-formula').textContent = data.molecular_formula || 'N/A';
    document.getElementById('val-mw').textContent = data.molecular_weight || 'N/A';
    document.getElementById('val-asphericity').textContent = data.asphericity ?? 'N/A';
    document.getElementById('val-eccentricity').textContent = data.eccentricity ?? 'N/A';

    // Update overlay chips
    document.getElementById('chip-isomer-name').textContent = `Compound: (${chirality})-${drugName}`;
    document.getElementById('chip-cip').textContent = `CIP: (${chirality}) Stereocenter`;
    document.getElementById('chip-energy').textContent = `Energy: ${data.lowest_energy_kcal_mol ? data.lowest_energy_kcal_mol + ' kcal/mol' : 'Optimized'}`;

    // Populate conformers table
    const tbody = document.getElementById('conformers-tbody');
    if (data.conformers && data.conformers.length > 0) {
      tbody.innerHTML = data.conformers.map(c => `
        <tr>
          <td>#${c.conformer_id}</td>
          <td>${c.energy_kcal_mol} kcal/mol</td>
          <td style="color: ${c.relative_energy_kcal_mol === 0 ? 'var(--accent-green)' : 'var(--text-main)'}; font-weight: 500;">
            ${c.relative_energy_kcal_mol} kcal/mol
          </td>
          <td>
            ${c.is_bioactive_candidate ? '<span class="badge badge-green">Candidate</span>' : '<span class="badge badge-crimson">High Strain</span>'}
          </td>
        </tr>
      `).join('');
    }

    // CRITICAL: Always store lowest_energy_molblock so it's ready when switching to 3D tab
    if (data.lowest_energy_molblock) {
      currentMolBlock = data.lowest_energy_molblock;
      if (viewer3d) {
        render3DMolBlock(currentMolBlock);
      }
    }
  } catch (err) {
    console.error('3D Conformer Loading Error:', err);
  }
}

function render3DMolBlock(molblock) {
  if (!viewer3d || !molblock) return;
  try {
    viewer3d.clear();
    viewer3d.addModel(molblock, 'sdf');
    applyViewerStyle();
    viewer3d.zoomTo({}, 0);
    viewer3d.render();

    disableCanvasWheelZoom();

    if (viewer3d.rotationGroup) {
      standardZ = viewer3d.rotationGroup.position.z;
      standardDistance = Math.max(1, viewer3d.CAMERA_Z - standardZ);
    }
    currentZoomPercent = 100;
    updateZoomUI(100);
  } catch (err) {
    console.error('Error rendering 3D MolBlock:', err);
  }
}

function toggleConformerChirality() {
  loadOppositeIsomer();
}

// --- Knowledge Graph Visualization ---
// Eudismic ratio per target, computed from the graph data on the page: the larger affinity value divided by
// the smaller one for every target measured on both enantiomers (same affinity type and unit only).
// A lower Kd/Ki/IC50 means tighter binding, so the isomer with the smaller value is the stronger one.
function eudismicBadgeText(data) {
  const byGene = {};
  (data.isomeric_profiles || []).forEach(p => {
    p.target_bindings.forEach(b => {
      const gene = b.target.gene_symbol || b.target.id;
      (byGene[gene] = byGene[gene] || {})[p.isomer.chirality] = b.affinity;
    });
  });
  const parts = [];
  Object.entries(byGene).forEach(([gene, v]) => {
    if (!v.R || !v.S) return;
    if (v.R.affinity_type !== v.S.affinity_type || v.R.affinity_unit !== v.S.affinity_unit) return;
    const r = Number(v.R.affinity_value), s = Number(v.S.affinity_value);
    if (!(r > 0) || !(s > 0)) return;
    parts.push(`${gene} ${(Math.max(r, s) / Math.min(r, s)).toFixed(1)}:1 (${s < r ? 'S' : 'R'} stronger)`);
  });
  return parts.length ? `Eudismic Ratio: ${parts.join('; ')}` : 'Eudismic Ratio: not available';
}

async function renderKnowledgeGraph(drugName) {
  const container = document.getElementById('graph-svg-container');
  const details = document.getElementById('kg-details-content');
  if (!container) return;

  try {
    const res = await fetch(`/api/v1/graph/drug/${drugName}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    document.getElementById('kg-drug-badge').textContent = `${drugName} Subgraph`;
    const disparityBadge = document.getElementById('kg-disparity-badge');
    if (disparityBadge) disparityBadge.textContent = eudismicBadgeText(data);
    
    // Draw SVG Subgraph
    drawSVGGraph(container, data);

    // Populate Disparity Pane
    let html = `
      <h4 style="color: var(--text-main); margin-bottom: 8px; font-size: 14px; font-weight: 700;">Stereoisomeric Divergence Analysis</h4>
      <p style="font-size: 13px; color: var(--text-muted); margin-bottom: 12px;">Discovered <strong>${data.isomer_count} stereoisomers</strong> for parent compound <strong>${drugName}</strong>.</p>
    `;

    data.isomeric_profiles.forEach(p => {
      const iso = p.isomer;
      const roleColor = iso.eudismic_role && iso.eudismic_role.includes('Teratogen') ? 'var(--accent-crimson)' : 'var(--accent-brick)';
      html += `
        <div style="margin-top: 12px; padding: 12px; background: #FFFFFF; border: 1px solid var(--border-subtle); border-radius: var(--radius-sm);">
          <div style="display: flex; justify-content: space-between; align-items: center;">
            <strong style="color: ${roleColor}; font-size: 13.5px;">${iso.name}</strong>
            <span class="badge badge-brick">${iso.chirality}-Enantiomer</span>
          </div>
          <div style="font-size: 12px; color: var(--text-muted); margin-top: 4px;">Role: ${iso.eudismic_role || 'Unspecified'}</div>
          
          <div style="margin-top: 8px;">
            <span style="font-size: 11.5px; font-weight: 600; color: var(--text-dim); text-transform: uppercase;">Target Binding Affinities:</span>
            <ul style="margin-left: 18px; font-size: 12.5px; margin-top: 3px;">
              ${p.target_bindings.map(b => `
                <li><strong>${b.target.name || b.target.id}</strong> (${b.target.gene_symbol || ''}): 
                    <span style="color: var(--accent-brick); font-family: var(--font-mono); font-weight: 600;">${b.affinity.affinity_type} = ${b.affinity.affinity_value} ${b.affinity.affinity_unit}</span>
                </li>
              `).join('')}
            </ul>
          </div>

          ${p.clinical_liabilities.length > 0 ? `
            <div style="margin-top: 8px;">
              <span style="font-size: 11.5px; font-weight: 600; color: var(--accent-crimson); text-transform: uppercase;">Clinical Hazards:</span>
              <ul style="margin-left: 18px; font-size: 12px; color: #991B1B; margin-top: 3px;">
                ${p.clinical_liabilities.map(l => `
                  <li><strong>${l.liability.name}</strong> [${l.liability.severity}]: ${l.liability.mechanism}</li>
                `).join('')}
              </ul>
            </div>
          ` : ''}
        </div>
      `;
    });

    details.innerHTML = html;
  } catch (err) {
    container.innerHTML = `<p style="color: var(--text-dim);">Could not load graph: ${err.message}</p>`;
  }
}

function drawSVGGraph(container, data) {
  const width = container.clientWidth || 550;
  const height = container.clientHeight || 450;
  const centerX = width / 2;
  const centerY = height / 2;

  let svg = `
    <svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <radialGradient id="grad-drug" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="#C0392B"/>
          <stop offset="100%" stop-color="#992D1D"/>
        </radialGradient>
        <radialGradient id="grad-isomer-s" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="#10B981"/>
          <stop offset="100%" stop-color="#059669"/>
        </radialGradient>
        <radialGradient id="grad-isomer-r" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="#EF4444"/>
          <stop offset="100%" stop-color="#B91C1C"/>
        </radialGradient>
        <radialGradient id="grad-target" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="#64748B"/>
          <stop offset="100%" stop-color="#334155"/>
        </radialGradient>
        <radialGradient id="grad-liab" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stop-color="#F59E0B"/>
          <stop offset="100%" stop-color="#B45309"/>
        </radialGradient>
      </defs>
  `;

  // Draw Edges First
  svg += `
    <line x1="${centerX}" y1="${centerY}" x2="${centerX - 130}" y2="${centerY - 80}" stroke="#CBD5E1" stroke-width="2"/>
    <line x1="${centerX}" y1="${centerY}" x2="${centerX + 130}" y2="${centerY - 80}" stroke="#CBD5E1" stroke-width="2"/>
    <line x1="${centerX - 130}" y1="${centerY - 80}" x2="${centerX - 170}" y2="${centerY + 100}" stroke="#94A3B8" stroke-width="2" stroke-dasharray="4"/>
    <line x1="${centerX + 130}" y1="${centerY - 80}" x2="${centerX + 170}" y2="${centerY + 100}" stroke="#F59E0B" stroke-width="2" stroke-dasharray="4"/>
    <line x1="${centerX + 130}" y1="${centerY - 80}" x2="${centerX - 170}" y2="${centerY + 100}" stroke="#94A3B8" stroke-width="2" stroke-dasharray="4"/>
  `;

  // Center: Parent Drug
  svg += `
    <g transform="translate(${centerX}, ${centerY})">
      <circle r="36" fill="url(#grad-drug)" filter="drop-shadow(0 2px 6px rgba(178, 58, 34, 0.35))"/>
      <text fill="#FFFFFF" font-family="Outfit, sans-serif" font-weight="700" font-size="12" text-anchor="middle" dy="4">${data.query_drug}</text>
      <text fill="rgba(255,255,255,0.85)" font-family="Inter, sans-serif" font-size="9" text-anchor="middle" dy="16">Parent Drug</text>
    </g>
  `;

  // Left: (R)-Enantiomer
  svg += `
    <g transform="translate(${centerX - 130}, ${centerY - 80})">
      <circle r="30" fill="url(#grad-isomer-r)" filter="drop-shadow(0 2px 5px rgba(239, 68, 68, 0.3))"/>
      <text fill="#FFFFFF" font-family="Outfit, sans-serif" font-weight="700" font-size="11" text-anchor="middle" dy="4">(R)-Isomer</text>
    </g>
  `;

  // Right: (S)-Enantiomer
  svg += `
    <g transform="translate(${centerX + 130}, ${centerY - 80})">
      <circle r="30" fill="url(#grad-isomer-s)" filter="drop-shadow(0 2px 5px rgba(16, 185, 129, 0.3))"/>
      <text fill="#FFFFFF" font-family="Outfit, sans-serif" font-weight="700" font-size="11" text-anchor="middle" dy="4">(S)-Isomer</text>
    </g>
  `;

  // Bottom Left: Primary Target
  svg += `
    <g transform="translate(${centerX - 170}, ${centerY + 100})">
      <circle r="28" fill="url(#grad-target)" filter="drop-shadow(0 2px 5px rgba(51, 65, 85, 0.3))"/>
      <text fill="#FFFFFF" font-family="Outfit, sans-serif" font-weight="700" font-size="11" text-anchor="middle" dy="4">Target Protein</text>
      <text fill="rgba(255,255,255,0.85)" font-family="Inter, sans-serif" font-size="9" text-anchor="middle" dy="16">Active Pocket</text>
    </g>
  `;

  // Bottom Right: Clinical Hazard / Liability
  svg += `
    <g transform="translate(${centerX + 170}, ${centerY + 100})">
      <circle r="28" fill="url(#grad-liab)" filter="drop-shadow(0 2px 5px rgba(217, 119, 6, 0.3))"/>
      <text fill="#FFFFFF" font-family="Outfit, sans-serif" font-weight="700" font-size="11" text-anchor="middle" dy="4">Hazard / Liab</text>
      <text fill="rgba(255,255,255,0.85)" font-family="Inter, sans-serif" font-size="9" text-anchor="middle" dy="16">Disparity Path</text>
    </g>
  `;

  svg += `</svg>`;
  container.innerHTML = svg;
}

// --- Benchmark Runner ---
async function loadBenchmarkInitial() {
  await executeBenchmark();
}

async function executeBenchmark() {
  const btn = document.getElementById('btn-run-benchmark');
  if (btn) btn.disabled = true;

  try {
    const res = await fetch('/api/v1/evaluation/benchmark');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    const m = data.metrics;
    const v1 = m.chiralgraph_rag;
    const v2 = m.chiralgraph_rag_compound_filter;
    const naive = m.naive_rag;
    const n = data.total_benchmark_queries;
    const pct = (x) => `${x.pct}%`;
    const frac = (x) => `${x.count}/${n} (${x.pct}%)`;
    // Scorecards describe v2, the default retriever
    document.getElementById('bm-disc').textContent = m.delta_improvements_compound_filter.discrimination_accuracy_gain;
    document.getElementById('bm-halluc').textContent = m.delta_improvements_compound_filter.isomer_only_hallucination_change;
    document.getElementById('bm-prec').textContent = pct(v2.affinity_correct_rate);
    document.getElementById('bm-guard').textContent = pct(v2.hallucination_rate);
    const scope = document.getElementById('bm-scope');
    if (scope) {
      scope.textContent = `${n} queries, ${data.corpus_chunks} corpus chunks, top-k ${data.top_k}. ${data.scope}`;
    }

    const rows = [
      ['Isomer discrimination (strict)', frac(naive.stereoisomer_discrimination_rate), frac(v1.stereoisomer_discrimination_rate), frac(v2.stereoisomer_discrimination_rate)],
      ['Isomer discrimination (racemate chunks labelled)', frac(naive.discrimination_rate_racemate_flagged), frac(v1.discrimination_rate_racemate_flagged), frac(v2.discrimination_rate_racemate_flagged)],
      ['Isomer-conflation hallucination', frac(naive.isomer_only_hallucination_rate), frac(v1.isomer_only_hallucination_rate), frac(v2.isomer_only_hallucination_rate)],
      ['Any-source hallucination', frac(naive.hallucination_rate), frac(v1.hallucination_rate), frac(v2.hallucination_rate)],
      ['Wrong-target value (right drug and isomer, other target)', frac(naive.target_mismatch_rate), frac(v1.target_mismatch_rate), frac(v2.target_mismatch_rate)],
      ['Target-aware hallucination', frac(naive.target_aware_hallucination_rate), frac(v1.target_aware_hallucination_rate), frac(v2.target_aware_hallucination_rate)],
      ['Affinity correct (within 5%)', frac(naive.affinity_correct_rate), frac(v1.affinity_correct_rate), frac(v2.affinity_correct_rate)],
      ['Mean precision@k', naive.mean_precision_at_k, v1.mean_precision_at_k, v2.mean_precision_at_k],
      ['Mean recall', naive.mean_recall, v1.mean_recall, v2.mean_recall],
    ];
    document.getElementById('bm-compare-tbody').innerHTML = rows.map(r => `
      <tr><td><strong>${escapeHtml(r[0])}</strong></td><td>${escapeHtml(r[1])}</td><td>${escapeHtml(r[2])}</td><td>${escapeHtml(r[3])}</td></tr>
    `).join('');
    const note = document.getElementById('bm-compare-note');
    if (note) {
      const d = data.discrimination_definitions || {};
      note.textContent = `${d.discrimination_rate_racemate_flagged || ''} v2's retrieval numbers are close to structural on a corpus this small.`;
    }

    const v1Rows = data.detailed_case_results;
    const v2Rows = data.detailed_case_results_compound_filter;
    const isolated = (strict, flagged) => strict
      ? '<span class="badge badge-green">Isolated</span>'
      : (flagged ? '<span class="badge badge-amber">Racemate labelled</span>' : '<span class="badge badge-crimson">Mixed</span>');
    const tbody = document.getElementById('benchmark-tbody');
    tbody.innerHTML = v1Rows.map((r, i) => {
      const r2 = v2Rows[i];
      return `
      <tr>
        <td style="font-family: var(--font-mono); font-weight: 600;">${escapeHtml(r.query_id)}</td>
        <td><strong>${escapeHtml(r.compound)}</strong> (${escapeHtml(r.target_chirality)})</td>
        <td>${r.naive_rag_hallucinated ? '<span class="badge badge-crimson">Hallucinated</span>' : '<span class="badge badge-green">Clean</span>'}</td>
        <td>${isolated(r.chiralgraph_rag_discriminated, r.chiralgraph_rag_discriminated_if_flagged)}</td>
        <td>${isolated(r2.chiralgraph_rag_discriminated, r2.chiralgraph_rag_discriminated_if_flagged)}</td>
        <td>${r2.chiralgraph_affinity_matched ? '<span class="badge badge-brick">Within tolerance</span>' : '<span class="badge badge-amber">Mismatch</span>'}</td>
        <td>${r2.chiralgraph_rag_hallucinated ? '<span class="badge badge-amber">Foreign evidence</span>' : (r2.chiralgraph_rag_target_mismatch ? '<span class="badge badge-amber">Other target</span>' : '<span class="badge badge-green">Clean</span>')}</td>
      </tr>`;
    }).join('');
  } catch (err) {
    console.error('Benchmark error:', err);
  } finally {
    if (btn) btn.disabled = false;
  }
}
