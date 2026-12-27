
'use client';

import { useRef, useState } from 'react';

interface Prediction {
  filename: string;
  predicted_class: string;
  predicted_confidence: number;
  patch_index: number;
  gradcam: string;
  originalPreview: string;
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:5000';

export default function FileDropzone() {
  const inputRef = useRef<HTMLInputElement>(null);

  const [files, setFiles] = useState<File[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [results, setResults] = useState<Prediction[]>([]);
  const [isDragging, setIsDragging] = useState(false);

  // Add selected images
  const addFiles = (selected: FileList | null) => {
    if (!selected) return;

    const images = Array.from(selected).filter(
      (file) =>
        file.type === 'image/jpeg' ||
        /\.(jpg|jpeg)$/i.test(file.name)
    );

    if (images.length === 0) {
      setError('Please select JPG or JPEG images.');
      return;
    }

    setError('');
    setResults([]);
    setFiles((prev) => [...prev, ...images]);
  };

  // Remove image
  const removeFile = (index: number) => {
    setFiles((prev) => prev.filter((_, i) => i !== index));
    setResults([]);
  };

  // Upload and analyze images
  const uploadImages = async () => {
    if (files.length === 0 || loading) return;

    setLoading(true);
    setError('');
    setResults([]);

    const predictions: Prediction[] = [];

    try {
      for (const file of files) {
        const response = await fetch(
          `${API_URL}/resnet_prediction`,
          {
            method: 'POST',
            headers: {
              'Content-Type': file.type || 'application/octet-stream',
            },
            body: file,
          }
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(
            data.error || `Server error: ${response.status}`
          );
        }

        predictions.push({
          filename: file.name,
          predicted_class: data.predicted_class,
          predicted_confidence: data.predicted_confidence,
          patch_index: data.patch_index,
          gradcam: data.gradcam,
          originalPreview: URL.createObjectURL(file),
        });

        // Show results progressively
        setResults([...predictions]);
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Something went wrong.'
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">

      {/* Upload area */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          addFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        className={`flex min-h-64 cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-8 text-center transition ${
          isDragging
            ? 'border-blue-400 bg-blue-500/10'
            : 'border-white/15 bg-white/[0.03] hover:border-white/30'
        }`}
      >
        <div className="mb-5 flex h-14 w-14 items-center justify-center rounded-2xl bg-blue-500/10 text-2xl text-blue-400">
          ↑
        </div>

        <h3 className="text-base font-medium">
          Drop your images here
        </h3>

        <p className="mt-2 text-sm text-zinc-500">
          or click to browse files
        </p>

        <span className="mt-5 rounded-lg bg-white/10 px-3 py-1.5 text-xs text-zinc-400">
          JPG / JPEG
        </span>

        <input
          ref={inputRef}
          type="file"
          accept=".jpg,.jpeg,image/jpeg"
          multiple
          hidden
          onChange={(e) => {
            addFiles(e.target.files);
            e.target.value = '';
          }}
        />
      </div>

      {/* Selected files */}
      {files.length > 0 && (
        <div className="rounded-xl border border-white/10 bg-white/[0.03] p-5">

          <div className="mb-4 flex items-center justify-between">
            <h3 className="font-medium">Selected images</h3>

            <span className="text-xs text-zinc-500">
              {files.length} files
            </span>
          </div>

          <div className="space-y-2">
            {files.map((file, index) => (
              <div
                key={`${file.name}-${file.lastModified}-${index}`}
                className="flex items-center justify-between rounded-lg bg-white/[0.04] px-4 py-3"
              >
                <div className="min-w-0">
                  <p className="truncate text-sm">{file.name}</p>

                  <p className="mt-1 text-xs text-zinc-500">
                    {(file.size / 1024).toFixed(1)} KB
                  </p>
                </div>

                <button
                  type="button"
                  disabled={loading}
                  onClick={() => removeFile(index)}
                  className="ml-3 rounded-lg px-3 py-2 text-sm text-zinc-500 hover:bg-white/10 hover:text-white disabled:opacity-40"
                >
                  ✕
                </button>
              </div>
            ))}
          </div>

          {/* Analyze button */}
          <button
            type="button"
            onClick={uploadImages}
            disabled={loading || files.length === 0}
            className="mt-5 flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 px-5 py-3 text-sm font-medium text-white transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? (
              <>
                <span className="animate-spin">⟳</span>
                Analyzing images...
              </>
            ) : (
              <>
                <span>↑</span>
                Analyze images
              </>
            )}
          </button>
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="rounded-xl border border-red-500/20 bg-red-500/10 p-4 text-sm text-red-400">
          {error}
        </div>
      )}

      {/* Results */}
      {results.length > 0 && (
        <div className="space-y-5">

          <h3 className="text-lg font-medium">
            Analysis results
          </h3>

          {results.map((result, index) => {
            const gradcamSrc = result.gradcam.startsWith('data:image/')
              ? result.gradcam
              : `data:image/png;base64,${result.gradcam}`;

            return (
              <div
                key={`${result.filename}-${index}`}
                className="rounded-xl border border-white/10 bg-white/[0.03] p-5"
              >
                <h4 className="mb-4 font-medium">
                  {result.filename}
                </h4>

                {/* Images */}
                <div className="grid grid-cols-1 gap-5 md:grid-cols-2">

                  {/* Original */}
                  <div>
                    <p className="mb-2 text-sm text-zinc-400">
                      Original image
                    </p>

                    <img
                      src={result.originalPreview}
                      alt={`Original ${result.filename}`}
                      className="max-h-96 w-full rounded-xl object-contain"
                    />
                  </div>

                  {/* Grad-CAM */}
                  <div>
                    <p className="mb-2 text-sm text-zinc-400">
                      Grad-CAM
                    </p>

                    <img
                      src={gradcamSrc}
                      alt={`Grad-CAM ${result.filename}`}
                      className="max-h-96 w-full rounded-xl object-contain"
                    />
                  </div>

                </div>

                {/* Prediction information */}
                <div className="mt-5 grid grid-cols-1 gap-4 border-t border-white/10 pt-4 sm:grid-cols-3">

                  <div>
                    <p className="text-xs text-zinc-500">
                      Predicted class
                    </p>

                    <p className="mt-1 font-medium text-blue-400">
                      {result.predicted_class}
                    </p>
                  </div>

                  <div>
                    <p className="text-xs text-zinc-500">
                      Confidence
                    </p>

                    <p className="mt-1 font-medium">
                      {(result.predicted_confidence * 100).toFixed(1)}%
                    </p>
                  </div>

                  <div>
                    <p className="text-xs text-zinc-500">
                      Patch index
                    </p>

                    <p className="mt-1 font-medium">
                      {result.patch_index}
                    </p>
                  </div>

                </div>
              </div>
            );
          })}
        </div>
      )}

    </div>
  );
}
