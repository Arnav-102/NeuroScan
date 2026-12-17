// NeuroScan AI - Client-Side ONNX Runtime Web Controller

const CONFIG = {
    LABELS: ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary'],
    MODEL_PATH: './model.onnx',
    THRESHOLD: 0.65,
    COLORS: {
        SAFE: '#10b981',
        DANGER: '#ef4444',
        WARNING: '#f59e0b',
        NEUTRAL: '#3b82f6'
    },
    INFO_DB: {
        'Glioma': 'Predicted class: Glioma. Investigative research tool only — consult a qualified radiologist or neuro-oncologist for clinical evaluation.',
        'Meningioma': 'Predicted class: Meningioma. Investigative research tool only — consult a qualified medical professional for clinical interpretation.',
        'Pituitary': 'Predicted class: Pituitary adenoma. Investigative research tool only — consult a qualified medical professional for clinical evaluation.',
        'No Tumor': 'Predicted class: No Tumor detected among the four trained MRI categories. Always confirm with qualified medical review.'
    }
};

let session = null;
let sessionReady = null;
let ringTimer = null;
let typeWriterTimer = null;

document.addEventListener('DOMContentLoaded', () => {
    sessionReady = initSystem();
    setupEventHandlers();
});

function setEngineStatus(text, color, glow = false) {
    const dot = document.querySelector('.status-dot');
    const statusText = document.getElementById('engine-status-text');
    if (dot) {
        dot.style.background = color;
        dot.style.boxShadow = glow ? `0 0 10px ${color}` : 'none';
    }
    if (statusText) {
        statusText.innerText = text;
    }
}

async function initSystem() {
    setEngineStatus('LOADING ONNX MODEL', CONFIG.COLORS.WARNING, false);
    try {
        if (typeof ort === 'undefined') throw new Error('ONNX Runtime Web failed to load');
        session = await ort.InferenceSession.create(CONFIG.MODEL_PATH);
        setEngineStatus('ENGINE READY', CONFIG.COLORS.SAFE, true);
        return session;
    } catch (e) {
        console.error('Model initialization failed:', e);
        setEngineStatus('ENGINE ERROR', CONFIG.COLORS.DANGER, false);
        alert('Failed to load ONNX inference model in browser.');
        return null;
    }
}

function setupEventHandlers() {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const resetBtn = document.getElementById('reset-btn');
    const downloadBtn = document.getElementById('download-btn');

    if (dropZone && fileInput) {
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.style.borderColor = CONFIG.COLORS.NEUTRAL;
            dropZone.style.backgroundColor = 'rgba(59, 130, 246, 0.1)';
        });

        dropZone.addEventListener('dragleave', (e) => {
            e.preventDefault();
            dropZone.style.borderColor = '';
            dropZone.style.backgroundColor = '';
        });

        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.style.borderColor = '';
            dropZone.style.backgroundColor = '';
            if (e.dataTransfer.files.length) handleInput(e.dataTransfer.files[0]);
        });

        dropZone.addEventListener('click', () => fileInput.click());
    }

    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length) handleInput(e.target.files[0]);
        });
    }

    if (resetBtn) resetBtn.addEventListener('click', resetDashboard);
    if (downloadBtn) downloadBtn.addEventListener('click', generateReport);
}

function handleInput(file) {
    if (!file.type.startsWith('image/')) {
        alert('INVALID INPUT: Please select an image file (.jpg, .png, .webp).');
        return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById('drop-zone').classList.add('hidden');
        document.getElementById('preview-container').classList.remove('hidden');

        const img = document.getElementById('preview-image');
        const wrapper = document.querySelector('.image-wrapper');
        if (wrapper) wrapper.classList.add('scanning');

        img.onload = async () => {
            const resEl = document.getElementById('res-value');
            if (resEl) resEl.innerText = `${img.naturalWidth}x${img.naturalHeight} -> 224x224`;

            document.getElementById('results-section').classList.remove('hidden');
            setEngineStatus('RUNNING INFERENCE', CONFIG.COLORS.NEUTRAL, false);

            if (!session && sessionReady) {
                await sessionReady;
            }
            await runAnalysis(img);
        };

        img.src = e.target.result;
        img.style.opacity = '1';
    };
    reader.readAsDataURL(file);
}

function resetDashboard() {
    if (ringTimer) {
        clearInterval(ringTimer);
        ringTimer = null;
    }
    if (typeWriterTimer) {
        clearTimeout(typeWriterTimer);
        typeWriterTimer = null;
    }

    document.getElementById('results-section').classList.add('hidden');
    document.getElementById('preview-container').classList.add('hidden');
    document.getElementById('drop-zone').classList.remove('hidden');
    document.getElementById('file-input').value = '';
    const img = document.getElementById('preview-image');
    img.onload = null;
    img.src = '';
    img.style.opacity = '0';

    const resEl = document.getElementById('res-value');
    const typeEl = document.getElementById('type-value');
    if (resEl) resEl.innerText = '--';
    if (typeEl) typeEl.innerText = 'CLIENT-SIDE ONNX';

    document.getElementById('description-text').innerText = 'AWAITING DATA...';
    updateConfidenceRing(0, CONFIG.COLORS.NEUTRAL);

    const scannerBar = document.querySelector('.scanner-bar');
    const scanOverlay = document.querySelector('.scan-overlay-grid');
    const wrapper = document.querySelector('.image-wrapper');
    if (wrapper) wrapper.classList.remove('scanning');
    if (scannerBar) scannerBar.style.display = 'block';
    if (scanOverlay) scanOverlay.style.display = 'block';
    if (session) {
        setEngineStatus('ENGINE READY', CONFIG.COLORS.SAFE, true);
    }
}

async function runAnalysis(imageElement) {
    if (!session) {
        setEngineStatus('MODEL UNAVAILABLE', CONFIG.COLORS.DANGER, false);
        return;
    }

    try {
        const t0 = performance.now();
        const tensor = await preprocessImage(imageElement);
        const results = await session.run({ input: tensor });
        const output = results.output.data;
        const probabilities = softmax(Array.from(output));
        const elapsedMs = Number((performance.now() - t0).toFixed(1));

        const typeEl = document.getElementById('type-value');
        if (typeEl) typeEl.innerText = `ONNX (${elapsedMs} ms)`;

        presentResults(probabilities, elapsedMs);
        setEngineStatus('ANALYSIS COMPLETE', CONFIG.COLORS.SAFE, true);
    } catch (e) {
        console.error('Inference Error:', e);
        setEngineStatus('INFERENCE ERROR', CONFIG.COLORS.DANGER, false);
    }
}

async function preprocessImage(imageElement) {
    const canvas = document.createElement('canvas');
    canvas.width = 224;
    canvas.height = 224;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(imageElement, 0, 0, 224, 224);
    const { data } = ctx.getImageData(0, 0, 224, 224);

    const float32Data = new Float32Array(3 * 224 * 224);
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];

    for (let i = 0; i < 224 * 224; i++) {
        float32Data[i] = ((data[i * 4] / 255) - mean[0]) / std[0];
        float32Data[i + 224 * 224] = ((data[i * 4 + 1] / 255) - mean[1]) / std[1];
        float32Data[i + 2 * 224 * 224] = ((data[i * 4 + 2] / 255) - mean[2]) / std[2];
    }
    return new ort.Tensor('float32', float32Data, [1, 3, 224, 224]);
}

function softmax(logits) {
    const maxLogit = Math.max(...logits);
    const scores = logits.map(l => Math.exp(l - maxLogit));
    const sum = scores.reduce((a, b) => a + b, 0);
    return scores.map(s => s / sum);
}

function presentResults(probabilities, elapsedMs) {
    const sorted = probabilities
        .map((p, i) => ({ label: CONFIG.LABELS[i], prob: p }))
        .sort((a, b) => b.prob - a.prob);

    const topResult = sorted[0];
    const isConfident = topResult.prob >= CONFIG.THRESHOLD;
    const topLabel = isConfident ? topResult.label : 'Inconclusive';
    const confidence = topResult.prob * 100;

    const labelEl = document.getElementById('top-prediction-label');
    labelEl.innerText = isConfident ? topResult.label.toUpperCase() : 'INCONCLUSIVE (LOW CONFIDENCE)';

    let statusHVal = CONFIG.COLORS.WARNING;
    if (isConfident) {
        if (topResult.label === 'No Tumor') statusHVal = CONFIG.COLORS.SAFE;
        else if (confidence > 80) statusHVal = CONFIG.COLORS.DANGER;
        else statusHVal = CONFIG.COLORS.WARNING;
    }

    document.documentElement.style.setProperty('--accent-color', statusHVal);
    document.querySelector('.primary-result-card').style.borderColor = statusHVal;
    updateConfidenceRing(confidence, statusHVal);

    const container = document.getElementById('predictions-container');
    container.innerHTML = '';
    sorted.forEach(item => {
        const pct = (item.prob * 100).toFixed(1);
        const div = document.createElement('div');
        div.className = 'data-card';
        div.innerHTML = `
            <div class="label">${item.label}</div>
            <div style="display:flex; justify-content:space-between; font-size:0.9rem;">
                <span>PROBABILITY</span>
                <span>${pct}%</span>
            </div>
            <div class="bar">
                <div class="bar-fill" style="width: ${pct}%; background: ${isConfident && item.label === topLabel ? statusHVal : '#555'}"></div>
            </div>
        `;
        container.appendChild(div);
    });

    const descText = isConfident
        ? (CONFIG.INFO_DB[topResult.label] || 'Analysis unavailable.')
        : `Top softmax confidence (${confidence.toFixed(1)}%) fell below ${(CONFIG.THRESHOLD * 100).toFixed(0)}% threshold. Input may not be a valid T1-weighted brain MRI slice.`;
    typeWriterEffect(
        document.getElementById('description-text'),
        `>> CLASS: ${topLabel}\n>> CONFIDENCE: ${confidence.toFixed(2)}% (${elapsedMs} ms)\n>> NOTES: ${descText}`
    );

    const scannerBar = document.querySelector('.scanner-bar');
    const scanOverlay = document.querySelector('.scan-overlay-grid');
    const wrapper = document.querySelector('.image-wrapper');
    if (wrapper) wrapper.classList.remove('scanning');
    if (scannerBar) scannerBar.style.display = 'none';
    if (scanOverlay) scanOverlay.style.display = 'none';
}

function updateConfidenceRing(percent, color) {
    if (ringTimer) {
        clearInterval(ringTimer);
        ringTimer = null;
    }

    const circle = document.querySelector('.progress-ring__circle');
    const radius = circle.r.baseVal.value;
    const circumference = radius * 2 * Math.PI;
    const offset = circumference - (percent / 100) * circumference;

    circle.style.strokeDashoffset = offset;
    circle.style.stroke = color;

    const valueEl = document.querySelector('.confidence-value');
    if (percent <= 0) {
        valueEl.innerText = '0.0%';
        return;
    }

    let current = 0;
    ringTimer = setInterval(() => {
        current += 2;
        if (current >= percent) {
            clearInterval(ringTimer);
            ringTimer = null;
            valueEl.innerText = percent.toFixed(1) + '%';
        } else {
            valueEl.innerText = current.toFixed(0) + '%';
        }
    }, 10);
}

function typeWriterEffect(element, text) {
    if (typeWriterTimer) {
        clearTimeout(typeWriterTimer);
        typeWriterTimer = null;
    }
    element.innerText = '';
    let i = 0;
    const speed = 12;

    function type() {
        if (i < text.length) {
            element.innerText += text.charAt(i);
            i++;
            typeWriterTimer = setTimeout(type, speed);
        } else {
            typeWriterTimer = null;
        }
    }
    type();
}

function imageElementToJpegDataUrl(imgElement) {
    const canvas = document.createElement('canvas');
    canvas.width = imgElement.naturalWidth || 224;
    canvas.height = imgElement.naturalHeight || 224;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(imgElement, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.92);
}

function generateReport() {
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF();

    const timestamp = new Date().toLocaleString();
    const uniqueId = 'NS-' + Date.now().toString().slice(-6);
    const topLabel = document.getElementById('top-prediction-label').innerText;
    const confidence = document.querySelector('.confidence-value').innerText;
    const imgElement = document.getElementById('preview-image');

    const dbKey = Object.keys(CONFIG.INFO_DB).find(key => key.toUpperCase() === topLabel);
    const description = dbKey
        ? CONFIG.INFO_DB[dbKey]
        : 'Inconclusive confidence. Verify image modality (brain MRI) and consult a qualified clinician.';

    const primaryColor = [20, 20, 20];
    const secondaryColor = [100, 100, 100];

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(22);
    doc.setTextColor(...primaryColor);
    doc.text('NeuroScan AI', 20, 20);

    doc.setFontSize(10);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(...secondaryColor);
    doc.text('Investigational Classification Report', 20, 26);

    doc.text(`ID: ${uniqueId}`, 190, 20, { align: 'right' });
    doc.text(`DATE: ${timestamp}`, 190, 26, { align: 'right' });

    doc.setDrawColor(200);
    doc.setLineWidth(0.5);
    doc.line(20, 35, 190, 35);

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(14);
    doc.setTextColor(...primaryColor);
    doc.text('FINDINGS', 20, 50);

    doc.setFontSize(12);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(...secondaryColor);
    doc.text('Classification:', 20, 60);
    doc.text('Confidence:', 20, 70);

    doc.setFont('helvetica', 'bold');
    doc.setTextColor(...primaryColor);
    doc.text(topLabel, 60, 60);
    doc.text(confidence, 60, 70);

    try {
        if (imgElement && imgElement.src) {
            const jpegData = imageElementToJpegDataUrl(imgElement);
            const imgSize = 40;
            const imgX = 150;
            const imgY = 45;
            doc.setDrawColor(220);
            doc.rect(imgX, imgY, imgSize, imgSize);
            doc.addImage(jpegData, 'JPEG', imgX, imgY, imgSize, imgSize);
            doc.setFontSize(8);
            doc.setTextColor(...secondaryColor);
            doc.text('Uploaded Scan', imgX + imgSize / 2, imgY + imgSize + 5, { align: 'center' });
        }
    } catch (e) {
        console.error('PDF Image Embedding Error:', e);
    }

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(12);
    doc.setTextColor(...primaryColor);
    doc.text('NOTES', 20, 110);

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(10);
    doc.setTextColor(...secondaryColor);
    const splitDesc = doc.splitTextToSize(description, 170);
    doc.text(splitDesc, 20, 120);

    doc.setDrawColor(200);
    doc.line(20, 270, 190, 270);

    doc.setFontSize(8);
    doc.setTextColor(150);
    doc.text('NeuroScan AI | Client-Side ONNX Runtime Web', 20, 278);
    doc.text('Investigational use only — not a medical diagnosis.', 190, 278, { align: 'right' });

    doc.save(`NeuroScan_${uniqueId}.pdf`);
}
