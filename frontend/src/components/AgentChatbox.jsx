import React, { useState, useRef, useEffect } from 'react';
import { Bot, Send, Loader2, KeyRound, Check } from 'lucide-react';
import { fetchGroqChatCompletion, generateBrowserAssistantReply } from '../browserInference';

/**
 * Lightweight inline Markdown renderer so **bold**, *italic*, headings, and bullet lists render cleanly
 */
function renderFormattedMessage(text) {
  if (!text) return null;
  const lines = String(text).split('\n');

  const formatInline = (line, lineIdx) => {
    const parts = line.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g);
    return parts.map((part, idx) => {
      if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
        return <strong key={`${lineIdx}-${idx}`} className="font-semibold text-slate-900">{part.slice(2, -2)}</strong>;
      }
      if (part.startsWith('*') && part.endsWith('*') && part.length > 2) {
        return <em key={`${lineIdx}-${idx}`} className="italic">{part.slice(1, -1)}</em>;
      }
      return <React.Fragment key={`${lineIdx}-${idx}`}>{part}</React.Fragment>;
    });
  };

  return (
    <div className="space-y-1.5 leading-relaxed">
      {lines.map((rawLine, idx) => {
        const line = rawLine.trim();
        if (!line) return <div key={idx} className="h-1" />;
        if (line.startsWith('### ')) {
          return <h4 key={idx} className="font-bold text-slate-900 text-sm pt-1">{formatInline(line.slice(4), idx)}</h4>;
        }
        if (line.startsWith('## ')) {
          return <h3 key={idx} className="font-bold text-slate-900 text-sm pt-1">{formatInline(line.slice(3), idx)}</h3>;
        }
        if (line.startsWith('- ') || line.startsWith('* ')) {
          return (
            <div key={idx} className="flex items-start gap-2 pl-1">
              <span className="text-teal-600 font-bold">•</span>
              <span className="flex-1">{formatInline(line.slice(2), idx)}</span>
            </div>
          );
        }
        return <p key={idx}>{formatInline(line, idx)}</p>;
      })}
    </div>
  );
}

export default function AgentChatbox({ context }) {
  const [messages, setMessages] = useState([
    { role: 'assistant', content: "Hi! I'm the DermaVision AI Diagnostic Assistant (powered by Groq LLM). I can help explain your classification results or answer questions about skin health. How can I help?" }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [groqApiKey, setGroqApiKey] = useState(() => {
    try {
      return localStorage.getItem('dermavision_groq_api_key') || import.meta.env.VITE_GROQ_API_KEY || '';
    } catch {
      return '';
    }
  });
  const [showKeyInput, setShowKeyInput] = useState(false);
  const [llmProvider, setLlmProvider] = useState('groq'); // 'groq' | 'hf'
  const messagesEndRef = useRef(null);

  const API_URL = import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? 'http://localhost:8000' : '');

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSaveKey = (val) => {
    setGroqApiKey(val);
    try {
      if (val.trim()) {
        localStorage.setItem('dermavision_groq_api_key', val.trim());
      } else {
        localStorage.removeItem('dermavision_groq_api_key');
      }
    } catch {
      // ignore storage errors
    }
  };

  const handleSend = async () => {
    if (!input.trim()) return;

    const userMessage = { role: 'user', content: input };
    setMessages(prev => [...prev, userMessage]);
    setInput('');
    setIsLoading(true);

    try {
      const chatHistory = messages.filter(m => m.role !== 'system');
      const updatedMessages = [...chatHistory, userMessage];
      let replyText = null;

      // 1. Call AWS Lambda LLM Proxy (supports Groq LPU + Hugging Face Serverless Inference API failover)
      try {
        replyText = await fetchGroqChatCompletion(updatedMessages, context, groqApiKey, llmProvider);
      } catch (groqErr) {
        console.warn("LLM call failed, trying fallback:", groqErr);
      }

      // 2. If local FastAPI backend is configured, try local SmolLM endpoint
      if (!replyText && API_URL) {
        try {
          const response = await fetch(`${API_URL}/api/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              messages: updatedMessages,
              context: context
            })
          });
          if (response.ok) {
            const data = await response.json();
            replyText = data.response;
          }
        } catch {
          replyText = null;
        }
      }

      // 3. Offline fallback
      if (!replyText) {
        replyText = generateBrowserAssistantReply(updatedMessages, context);
      }

      setMessages(prev => [...prev, { role: 'assistant', content: replyText }]);
    } catch (error) {
      console.error(error);
      setMessages(prev => [...prev, { role: 'assistant', content: `Error: ${error.message || "Couldn't process your question right now."}` }]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="bg-white border border-slate-200 rounded-2xl flex flex-col h-[540px] overflow-hidden shadow-sm mt-8">
      <div className="bg-slate-50 border-b border-slate-100 p-4 flex flex-col gap-3">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="bg-teal-100 text-teal-700 p-2 rounded-lg">
              <Bot size={20} />
            </div>
            <div>
              <h3 className="font-bold text-slate-800 text-sm">AI Diagnostic Assistant</h3>
              <p className="text-xs text-slate-500">
                {llmProvider === 'hf'
                  ? 'Powered by Hugging Face Serverless Inference + Groq Failover'
                  : 'Powered by Groq LPU (GPT-OSS 120B / Qwen 3.8) + HF Failover'}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <div className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5 text-[11px] font-bold">
              <button
                type="button"
                onClick={() => setLlmProvider('groq')}
                className={`px-2 py-1 rounded-md transition cursor-pointer ${
                  llmProvider === 'groq'
                    ? 'bg-teal-600 text-white'
                    : 'text-slate-600 hover:bg-slate-50'
                }`}
              >
                Groq LPU
              </button>
              <button
                type="button"
                onClick={() => setLlmProvider('hf')}
                className={`px-2 py-1 rounded-md transition cursor-pointer ${
                  llmProvider === 'hf'
                    ? 'bg-teal-600 text-white'
                    : 'text-slate-600 hover:bg-slate-50'
                }`}
              >
                🤗 HF Router
              </button>
            </div>

            <button
              type="button"
              onClick={() => setShowKeyInput(prev => !prev)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border bg-emerald-50 text-emerald-700 border-emerald-200 hover:bg-emerald-100 transition cursor-pointer"
            >
              {groqApiKey.trim() ? <Check size={14} /> : <KeyRound size={14} />}
              {groqApiKey.trim() ? 'Custom Key Active' : 'Cloud Connected'}
            </button>
          </div>
        </div>

        {showKeyInput && (
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 pt-1">
            <input
              type="password"
              value={groqApiKey}
              onChange={(e) => handleSaveKey(e.target.value)}
              placeholder="Optional: Enter custom Groq API Key (gsk_...) or leave blank to use built-in Groq key"
              className="flex-1 bg-white border border-slate-200 focus:border-teal-500 rounded-lg px-3 py-1.5 text-xs outline-none"
            />
            <button
              type="button"
              onClick={() => setShowKeyInput(false)}
              className="px-3 py-1.5 bg-teal-600 hover:bg-teal-700 text-white rounded-lg text-xs font-semibold transition cursor-pointer"
            >
              Done
            </button>
          </div>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4 bg-slate-50/50">
        {messages.map((msg, i) => (
          <div key={i} className={`flex gap-3 ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
            {msg.role === 'assistant' && (
              <div className="w-8 h-8 rounded-full bg-teal-100 text-teal-700 flex items-center justify-center shrink-0">
                <Bot size={16} />
              </div>
            )}
            <div className={`p-3 rounded-2xl max-w-[80%] text-sm ${
              msg.role === 'user'
                ? 'bg-teal-600 text-white rounded-tr-sm whitespace-pre-line'
                : 'bg-white border border-slate-200 text-slate-700 rounded-tl-sm'
            }`}>
              {msg.role === 'user' ? msg.content : renderFormattedMessage(msg.content)}
            </div>
          </div>
        ))}
        {isLoading && (
          <div className="flex gap-3 justify-start">
            <div className="w-8 h-8 rounded-full bg-teal-100 text-teal-700 flex items-center justify-center shrink-0">
              <Bot size={16} />
            </div>
            <div className="bg-white border border-slate-200 p-3 rounded-2xl rounded-tl-sm flex items-center gap-2 text-slate-500">
              <Loader2 size={16} className="animate-spin" />
              <span className="text-xs font-medium">Thinking via Groq...</span>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <div className="p-4 bg-white border-t border-slate-100">
        <div className="flex gap-2 relative">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleSend()}
            placeholder="Ask a question about your results..."
            className="flex-1 bg-slate-100 border-transparent focus:bg-white focus:border-teal-500 focus:ring-2 focus:ring-teal-200 rounded-xl px-4 py-3 text-sm transition-all outline-none"
          />
          <button
            onClick={handleSend}
            disabled={isLoading || !input.trim()}
            className="bg-teal-600 hover:bg-teal-700 text-white p-3 rounded-xl transition-colors disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center cursor-pointer"
          >
            <Send size={18} />
          </button>
        </div>
      </div>
    </div>
  );
}
