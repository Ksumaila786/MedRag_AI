"use client";

import React, { useState } from "react";
import axios from "axios";
import { 
  FileUp, Send, Loader2, FileText, CheckCircle2, AlertCircle, 
  Activity, Stethoscope, ChevronRight, HeartPulse, Globe
} from "lucide-react";

interface WebSource {
  source: string;
  url: string;
}

interface Message {
  role: "user" | "assistant";
  content: string;
  web_sources?: WebSource[]; // Used to display Tavily references
}

export default function MedRAGDashboard() {
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [uploadDetails, setUploadDetails] = useState<{ filename: string; chunks: number } | null>(null);
  
  // FIX: Initialized to null to remove the hardcoded dummy document from the UI
  const [currentUploadedFilename, setCurrentUploadedFilename] = useState<string | null>(null);
  
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);

  // Local MedRAG backend URL (or configured NEXT_PUBLIC_API_BASE_URL)
  const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000/api/v1";

  const handleFileUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    setUploading(true);
    setUploadStatus(null);

    try {
      const response = await axios.post(`${API_BASE}/upload/`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      
      const filename = file.name;
      const chunksCount = response.data.total_chunks_stored;

      setUploadStatus(`Successfully indexed ${filename}`);
      setUploadDetails({ filename: filename, chunks: chunksCount });
      setCurrentUploadedFilename(filename); // Set active file dynamically
    } catch (err: any) {
      setUploadStatus(`Error: ${err.response?.data?.detail || "Document parsing failed."}`);
    } finally {
      setUploading(false);
    }
  };

  const handleSendMessage = async (customQuery?: string) => {
    const textToSend = customQuery || query;
    if (!textToSend.trim() || loading) return;

    const userMessage = textToSend;
    if (!customQuery) setQuery("");
    
    // 1. Update UI immediately with user's message
    const newMessages: Message[] = [...messages, { role: "user", content: userMessage }];
    setMessages(newMessages);
    setLoading(true);

    try {
      // 2. Map existing previous messages to send as conversational memory
      // (Excluding the current message which is sent in the 'question' field)
      const historyPayload = messages.map((m) => ({
        role: m.role,
        content: m.content
      }));

      const response = await axios.post(`${API_BASE}/generate/`, {
        question: userMessage,
        filename: currentUploadedFilename,
        k: 6,
        history: historyPayload // Send memory to backend
      });

      // 3. Append AI response
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: response.data.generated_answer,
          web_sources: response.data.web_sources, // Only attach external web sources
        },
      ]);
    } catch (err: any) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Clinical AI Error: ${err.response?.data?.detail || "Failed to synthesize clinical findings."}`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const samplePrompts = [
    "What are the test results and reference intervals for Apo B and Fasting Glucose?",
    "What is the patient's hsCRP result and risk stratification level?",
    "What are the Lipid Association of India treatment goals for LDL-C in low risk?",
    "What factors are noted that can falsely lower HbA1c test results?"
  ];

  return (
    <div className="min-h-screen bg-slate-900 text-slate-100 flex flex-col font-sans antialiased">
      
      {/* Cleaned up Header - Less dense, more professional */}
      <header className="bg-slate-900 border-b border-slate-800 sticky top-0 z-50 px-6 py-4 flex items-center justify-between shadow-sm">
        <div className="flex items-center space-x-3">
          <div className="bg-indigo-600 text-white p-2 rounded-lg shadow flex items-center justify-center">
            <Stethoscope className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-white tracking-tight">MedRAG Clinical Intelligence</h1>
            <p className="text-xs text-slate-400">Diagnostic Assistant</p>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        {/* Left Panel: Cleaner Ingestion & Telemetry */}
        <div className="lg:col-span-4 flex flex-col gap-6">
          
          <div className="bg-slate-800/40 border border-slate-700/50 rounded-xl p-5 shadow-lg">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2 mb-4">
              <FileUp className="w-4 h-4 text-indigo-400" /> Upload Document
            </h2>

            <form onSubmit={handleFileUpload} className="space-y-4">
              <label className="border border-dashed border-slate-600 hover:border-indigo-500 rounded-lg p-6 flex flex-col items-center justify-center text-center cursor-pointer transition-all bg-slate-800/50 group">
                <FileText className="w-6 h-6 text-indigo-400 mb-2 group-hover:scale-110 transition-transform" />
                <span className="text-sm font-medium text-slate-300">
                  {file ? file.name : "Click to select file"}
                </span>
                <span className="text-[10px] text-slate-500 mt-1">Supports PDF, PNG, JPG</span>
                <input
                  type="file"
                  accept=".pdf,.png,.jpg,.jpeg"
                  onChange={(e) => setFile(e.target.files?.[0] || null)}
                  className="hidden"
                />
              </label>

              <button
                type="submit"
                disabled={!file || uploading}
                className="w-full bg-indigo-600 hover:bg-indigo-500 text-white font-medium text-sm py-2.5 rounded-lg transition disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
              >
                {uploading ? <Loader2 className="w-4 h-4 animate-spin" /> : null}
                {uploading ? "Processing..." : "Process Report"}
              </button>
            </form>

            {uploadStatus && (
              <div className={`mt-4 p-3 rounded-lg text-xs flex items-center gap-2 ${
                uploadStatus.startsWith("Error") ? "bg-red-500/10 text-red-400" : "bg-emerald-500/10 text-emerald-400"
              }`}>
                {uploadStatus.startsWith("Error") ? <AlertCircle className="w-4 h-4" /> : <CheckCircle2 className="w-4 h-4" />}
                {uploadStatus}
              </div>
            )}
          </div>

          {/* Active Session Diagnostics: ONLY renders if a file has been uploaded */}
          {currentUploadedFilename && (
            <div className="bg-slate-800/40 border border-slate-700/50 rounded-xl p-5 shadow-lg">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-4 flex items-center gap-2">
                <Activity className="w-4 h-4 text-indigo-400" /> Active Session Diagnostics
              </h3>
              <div className="space-y-3 text-sm">
                <div className="flex justify-between border-b border-slate-700/50 pb-2">
                  <span className="text-slate-400">Document:</span>
                  <span className="text-slate-200 truncate max-w-[150px]">{currentUploadedFilename}</span>
                </div>
                <div className="flex justify-between pb-2">
                  <span className="text-slate-400">Indexed Chunks:</span>
                  <span className="text-indigo-300">{uploadDetails?.chunks || 0} Vectors</span>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right Workspace: Chat Interface */}
        <div className="lg:col-span-8 flex flex-col bg-slate-800/40 border border-slate-700/50 rounded-xl shadow-lg h-[78vh] overflow-hidden">
          
          <div className="flex-1 overflow-y-auto p-6 space-y-6">
            {messages.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-center px-4">
                <HeartPulse className="w-12 h-12 text-indigo-500/50 mb-4 animate-pulse" />
                <h3 className="text-lg font-medium text-white mb-2">Clinical AI Ready</h3>
                <p className="text-sm text-slate-400 max-w-md mb-8">
                  Ask targeted diagnostic questions based on the uploaded report. Memory is enabled to retain conversational context.
                </p>
                <div className="w-full max-w-lg grid grid-cols-1 gap-3">
                  {samplePrompts.map((prompt, i) => (
                    <button
                      key={i}
                      onClick={() => handleSendMessage(prompt)}
                      className="p-3.5 rounded-lg bg-slate-800 border border-slate-700 hover:border-indigo-500/50 text-sm text-slate-300 text-left transition flex justify-between items-center group shadow-sm"
                    >
                      <span className="truncate pr-4">{prompt}</span>
                      <ChevronRight className="w-4 h-4 text-slate-500 group-hover:text-indigo-400 shrink-0" />
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg, index) => (
                <div key={index} className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}>
                  <div
                    className={`max-w-[85%] rounded-xl px-5 py-3.5 text-sm leading-relaxed shadow-md ${
                      msg.role === "user" 
                        ? "bg-indigo-600 text-white rounded-br-sm" 
                        : "bg-slate-800 text-slate-200 border border-slate-700 rounded-bl-sm"
                    }`}
                  >
                    <div className="whitespace-pre-wrap">{msg.content}</div>
                  </div>

                  {/* Render Web Sources ONLY when Tavily is used to pull external references */}
                  {msg.web_sources && msg.web_sources.length > 0 && (
                    <div className="mt-3 flex flex-col gap-1.5 text-xs max-w-[85%]">
                      <span className="text-slate-400 font-medium flex items-center gap-1.5 w-full mb-1">
                        <Globe className="w-3.5 h-3.5 text-indigo-400" /> External Clinical Guidelines Referenced:
                      </span>
                      <div className="flex flex-wrap gap-2">
                        {msg.web_sources.map((src, sIdx) => (
                          <a 
                            key={sIdx} 
                            href={src.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="bg-slate-800 text-indigo-300 border border-indigo-500/30 px-3 py-1.5 rounded-md hover:bg-slate-700 hover:border-indigo-400 transition flex items-center gap-2 truncate max-w-full shadow-sm"
                          >
                            <span className="truncate">{src.source}</span>
                          </a>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              ))
            )}

            {loading && (
              <div className="flex items-center gap-3 text-slate-400 text-sm bg-slate-800/50 border border-slate-700/50 p-3.5 rounded-lg w-fit shadow-sm">
                <Loader2 className="w-4 h-4 animate-spin text-indigo-400" />
                Analyzing clinical context and history...
              </div>
            )}
          </div>

          {/* Input Footer */}
          <form onSubmit={(e) => { e.preventDefault(); handleSendMessage(); }} className="p-4 border-t border-slate-700/50 bg-slate-800/30 flex gap-3">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask a follow-up question..."
              className="flex-1 bg-slate-900 border border-slate-700 rounded-lg px-4 py-3 text-sm text-slate-100 focus:outline-none focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition shadow-inner"
            />
            <button
              type="submit"
              disabled={loading || !query.trim()}
              className="bg-indigo-600 hover:bg-indigo-500 text-white px-5 rounded-lg transition disabled:opacity-50 flex items-center justify-center font-medium shadow-md"
            >
              <Send className="w-4 h-4" />
            </button>
          </form>
        </div>
      </main>
    </div>
  );
}