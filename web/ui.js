const worker = new Worker('worker.js');
const statusDiv = document.getElementById('status');
const outputDiv = document.getElementById('output');
const runBtn = document.getElementById('runBtn');

worker.onmessage = (e) => {
    const data = e.data;

    if (data.status === 'ready') {
        statusDiv.textContent = 'Runtime initialized. Downloading model.bin...';
        worker.postMessage({ action: 'load', modelUrl: 'model.bin' });
    } else if (data.status === 'status') {
        statusDiv.textContent = data.message;
        statusDiv.style.color = '#8b949e';
    } else if (data.status === 'loaded') {
        statusDiv.textContent = data.message;
        statusDiv.style.color = '#3fb950';
        runBtn.disabled = false;
    } else if (data.status === 'token') {
        outputDiv.textContent += data.token;
    } else if (data.status === 'done') {
        runBtn.disabled = false;
        runBtn.textContent = 'Run Inference';
    } else if (data.status === 'error') {
        statusDiv.textContent = 'Error: ' + data.message + ' (You can select a local .bin file above)';
        statusDiv.style.color = '#f85149';
        runBtn.disabled = true;
        runBtn.textContent = 'Run Inference';
    }
};

function runInference() {
    const prompt = document.getElementById('prompt').value;
    outputDiv.textContent = '';
    runBtn.disabled = true;
    runBtn.textContent = 'Generating...';
    worker.postMessage({ action: 'generate', prompt: prompt });
}

function loadLocalModel(event) {
    const file = event.target.files[0];
    if (!file) return;

    statusDiv.textContent = `Reading ${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB)...`;
    statusDiv.style.color = '#8b949e';
    runBtn.disabled = true;

    const reader = new FileReader();
    reader.onload = (e) => {
        worker.postMessage({ action: 'load_buffer', buffer: e.target.result });
    };
    reader.readAsArrayBuffer(file);
}