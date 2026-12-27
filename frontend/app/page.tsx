'use client';
import FileDropzone from "@/components/FileDropzone";

export default function Home() {
  return (
    <div className="">
      <nav>
        <a href="">Image Classifier</a>
        <a href="">Video Recognition</a>
      </nav>
      <main className="">
        <b>Here will be simple file uploader with table showing results of specific photos.</b>
        <FileDropzone></FileDropzone>
        <p>Also later there will be an option for yolo camera pcb recognizing</p>
      </main>
    </div>
  );
}
