'use client';

import { useState } from 'react';
import FileDropzone from '@/components/FileDropzone';

export default function Home() {
  const [activeTab, setActiveTab] = useState<'images' | 'video'>('images');

  return (
    <div className="min-h-screen bg-[#09090b] text-white">
      <nav className="border-b border-white/10">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
          <span className="text-lg font-semibold tracking-tight">
            PCBFlew<span className="text-blue-500">Detection</span>
          </span>

          <div className="flex gap-2">
            <button
              onClick={() => setActiveTab('images')}
              className={`rounded-lg px-4 py-2 text-sm transition ${
                activeTab === 'images'
                  ? 'bg-white/10 text-white'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              Image Classifier
            </button>

            <button
              onClick={() => setActiveTab('video')}
              className={`rounded-lg px-4 py-2 text-sm transition ${
                activeTab === 'video'
                  ? 'bg-white/10 text-white'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              Video Recognition
            </button>
          </div>
        </div>
      </nav>

      <main className="mx-auto max-w-4xl px-6 py-16">
        <div className="mb-10">
          <div className="mb-3 text-sm font-medium text-blue-400">
            COMPUTER VISION
          </div>

          <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
            {activeTab === 'images'
              ? 'Image classification'
              : 'Video recognition'}
          </h1>

          <p className="mt-3 text-zinc-400">
            {activeTab === 'images'
              ? 'Upload your images and let AI recognize their contents.'
              : 'Video recognition module will be available soon.'}
          </p>
        </div>

        {activeTab === 'images' ? (
          <>
            <FileDropzone />

            <section className="mt-12">
              <div className="mb-4 flex items-center justify-between">
                <h2 className="text-lg font-medium">Classification results</h2>
                <span className="text-xs text-zinc-500">YOLO integration</span>
              </div>

              <div className="overflow-hidden rounded-xl border border-white/10">
                <table className="w-full text-left text-sm">
                  <thead className="bg-white/[0.04] text-zinc-400">
                    <tr>
                      <th className="px-5 py-4 font-medium">Image</th>
                      <th className="px-5 py-4 font-medium">Detected object</th>
                      <th className="px-5 py-4 font-medium">Confidence</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td colSpan={3} className="px-5 py-10 text-center text-zinc-500">
                        No classification results yet.
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </section>
          </>
        ) : (
          <div className="rounded-xl border border-white/10 bg-white/[0.03] p-12 text-center">
            <p className="text-zinc-400">
              Video recognition is coming soon.
            </p>
          </div>
        )}
      </main>
    </div>
  );
}
