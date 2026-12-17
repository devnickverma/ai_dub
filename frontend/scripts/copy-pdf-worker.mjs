import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, "..");
const src = path.join(root, "node_modules", "pdfjs-dist", "build", "pdf.worker.min.mjs");
const publicDir = path.join(root, "public");
const dest = path.join(publicDir, "pdf.worker.min.mjs");

if (!fs.existsSync(src)) {
  console.error("pdfjs-dist worker not found at:", src);
  process.exit(1);
}

fs.mkdirSync(publicDir, { recursive: true });
fs.copyFileSync(src, dest);
console.log("Copied PDF.js worker to public/pdf.worker.min.mjs");
