var Module = {
    onRuntimeInitialized: function() {
        postMessage({ status: 'ready' });
    }
};

importScripts('barelm.js');

let ctx = null;
let callbackPtr = null;
const CACHE_NAME = 'barelm-weights-v1';

onmessage = async (e) => {
    const { action, prompt, modelUrl, buffer } = e.data;

    if (action === 'load') {
        try {
            // 1. Check if model is already cached in browser disk
            const cache = await caches.open(CACHE_NAME);
            const cachedResponse = await cache.match(modelUrl);

            if (cachedResponse) {
                postMessage({ status: 'status', message: 'Loading model from browser cache (offline)...' });
                const arrayBuf = await cachedResponse.arrayBuffer();
                const data = new Uint8Array(arrayBuf);

                Module.FS.writeFile('/model.bin', data);
                ctx = Module.ccall('barelm_init', 'number', ['string'], ['/model.bin']);
                if (!ctx) throw new Error('barelm_init failed on cached model');

                postMessage({ status: 'loaded', message: 'Model loaded from offline cache. Ready for inference.' });
                return;
            }

            // 2. If not cached, download with progress
            postMessage({ status: 'status', message: 'Connecting to model repository...' });
            const response = await fetch(modelUrl);
            if (!response.ok) throw new Error(`HTTP ${response.status}: Failed to fetch ${modelUrl}`);

            // Total uncompressed model size ~182 MB
            const expectedTotal = 182 * 1024 * 1024;
            const reader = response.body.getReader();
            let receivedLength = 0;
            let chunks = [];

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                chunks.push(value);
                receivedLength += value.length;

                const percent = Math.min(100, Math.round((receivedLength / expectedTotal) * 100));
                const mbReceived = (receivedLength / (1024 * 1024)).toFixed(1);
                const mbTotal = (expectedTotal / (1024 * 1024)).toFixed(1);

                postMessage({
                    status: 'status',
                    message: `Downloading: ${mbReceived} MB / ${mbTotal} MB (${percent}%)...`
                });
            }

            postMessage({ status: 'status', message: 'Mounting and saving to browser cache...' });

            const fullArray = new Uint8Array(receivedLength);
            let position = 0;
            for (let chunk of chunks) {
                fullArray.set(chunk, position);
                position += chunk.length;
            }
            chunks = null;

            // 3. Save to browser CacheStorage for future visits
            try {
                await cache.put(modelUrl, new Response(fullArray));
            } catch (cacheErr) {
                console.warn('Could not persist to CacheStorage:', cacheErr);
            }

            Module.FS.writeFile('/model.bin', fullArray);
            ctx = Module.ccall('barelm_init', 'number', ['string'], ['/model.bin']);
            if (!ctx) throw new Error('barelm_init returned NULL pointer');

            postMessage({ status: 'loaded', message: 'Model loaded and cached. Ready for inference.' });
        } catch (err) {
            postMessage({ status: 'error', message: err.message });
        }
    } else if (action === 'load_buffer') {
        try {
            postMessage({ status: 'status', message: 'Mounting local file to virtual memory...' });
            const data = new Uint8Array(buffer);
            Module.FS.writeFile('/model.bin', data);

            ctx = Module.ccall('barelm_init', 'number', ['string'], ['/model.bin']);
            if (!ctx) throw new Error('barelm_init returned NULL pointer');

            postMessage({ status: 'loaded', message: 'Local model loaded and ready for inference.' });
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