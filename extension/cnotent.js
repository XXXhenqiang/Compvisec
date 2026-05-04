// extension/content.js（最小可用框架）
(function() {
    const API_URL = "http://localhost:8848/api/analyze";
    const DEBOUNCE_MS = 2000;  // 停顿 2s 触发
    const SENTENCE_END = /[。！？.!?]/;
    
    let buffer = "";
    let timer = null;
    
    function analyzeSentence(text) {
        fetch(API_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: text, context: [], jurisdiction: "us-ccpa" })
        })
        .then(r => r.json())
        .then(data => console.log("[Compvisec]", data))
        .catch(e => console.error("[Compvisec] API error:", e));
    }
    
    document.addEventListener("input", (e) => {
        if (!e.target.matches("textarea, input[type='text'], [contenteditable='true']")) return;
        
        const val = e.target.value || e.target.innerText || "";
        buffer = val;
        
        // 句子结束符触发
        if (SENTENCE_END.test(val.slice(-1))) {
            analyzeSentence(val.split(SENTENCE_END).filter(Boolean).pop());
        }
        
        // Debounce 触发
        clearTimeout(timer);
        timer = setTimeout(() => {
            const sentences = val.split(SENTENCE_END).filter(Boolean);
            if (sentences.length) analyzeSentence(sentences.pop());
        }, DEBOUNCE_MS);
    });
})();