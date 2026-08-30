const worker = new Worker('worker.js');
const statusDiv = document.getElementById('status');
const outputDiv = document.getElementById('output');
const runBtn = document.getElementById('runBtn');

worker.onmessage = (e) => {
    const data = e.data;

    if (data.status === 'ready') {
        statusDiv.textContent = 'Runtime initialized. Starting model download...';
        worker.postMessage({ action: 'load', modelUrl: 'model.bin' });
    } else if (data.status === 'status') {
        statusDiv.textContent = data.message;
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
        statusDiv.textContent = 'Error: ' + data.message;
        statusDiv.style.color = '#f85149';
        runBtn.disabled = false;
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