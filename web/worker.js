var Module = {
    onRuntimeInitialized: function() {
        postMessage({ status: 'ready' });
    }
};

importScripts('barelm.js');

let ctx = null;
let callbackPtr = null;

onmessage = async (e) => {
    const { action, prompt, modelUrl, buffer } = e.data;

    if (action === 'load') {
        try {
            postMessage({ status: 'status', message: 'Fetching model weights (182 MB)...' });
            const response = await fetch(modelUrl);
            if (!response.ok) throw new Error(`HTTP ${response.status}: Failed to fetch ${modelUrl}`);

            const arrayBuf = await response.arrayBuffer();
            const data = new Uint8Array(arrayBuf);

            postMessage({ status: 'status', message: 'Mounting weights to virtual memory...' });
            Module.FS.writeFile('/model.bin', data);

            ctx = Module.ccall('barelm_init', 'number', ['string'], ['/model.bin']);
            if (!ctx) throw new Error('barelm_init returned NULL pointer');

            postMessage({ status: 'loaded', message: 'Model loaded and ready for inference.' });
        } catch (err) {
            postMessage({ status: 'error', message: err.message });
        }
    } else if (action === 'load_buffer') {
        try {
            postMessage({ status: 'status', message: 'Mounting uploaded file to virtual memory...' });
            const data = new Uint8Array(buffer);
            Module.FS.writeFile('/model.bin', data);

            ctx = Module.ccall('barelm_init', 'number', ['string'], ['/model.bin']);
            if (!ctx) throw new Error('barelm_init returned NULL pointer');

            postMessage({ status: 'loaded', message: 'Custom model loaded and ready for inference.' });
        } catch (err) {
            postMessage({ status: 'error', message: err.message });
        }
    } else if (action === 'generate') {
        if (!ctx) {
            postMessage({ status: 'error', message: 'Model is not initialized.' });
            return;
        }

        try {
            if (!callbackPtr) {
                callbackPtr = Module.addFunction((tokenPtr, userData) => {
                    const str = Module.UTF8ToString(tokenPtr);
                    postMessage({ status: 'token', token: str });
                }, 'vii');
            }

            Module.ccall(
                'barelm_generate',
                'number',
                ['number', 'string', 'number', 'number', 'number', 'number', 'number', 'number'],
                [ctx, prompt, 0.7, 0.9, 1.2, 128, callbackPtr, 0]
            );

            postMessage({ status: 'done' });
        } catch (err) {
            postMessage({ status: 'error', message: err.message });
        }
    }
};