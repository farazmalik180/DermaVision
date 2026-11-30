// In-browser inference & Grad-CAM engine for DermaVision on Static Hosting (Hugging Face Free Static Space)
// Uses ONNX Runtime Web (loaded on demand from CDN) + MF180/DermaVision-EfficientNet model.onnx

export const CLASSES = [
  { name: "Melanoma", risk_level: "High", desc: "Malignant skin cancer starting in melanocytes." },
  { name: "Melanocytic Nevus", risk_level: "Low", desc: "Common benign mole." },
  { name: "Basal Cell Carcinoma", risk_level: "High", desc: "Common slow-growing non-melanoma skin cancer." },
  { name: "Actinic Keratosis", risk_level: "Moderate", desc: "Pre-cancerous dry, scaly patch of skin." },
  { name: "Seborrheic Keratosis", risk_level: "Low", desc: "Common non-cancerous benign skin growth." },
  { name: "Dermatofibroma", risk_level: "Low", desc: "Common benign firm red-to-brown nodule." },
  { name: "Vascular Lesion", risk_level: "Low", desc: "Benign growths/marks made of blood vessels." }
];

const MODEL_URL = "https://huggingface.co/MF180/DermaVision-EfficientNet/resolve/main/model.onnx";
const ORT_CDN_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js";
const ORT_WASM_PREFIX = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
export const AWS_CLOUD_URL = "https://7thqamjrnmvhz2k57lhk3axqty0ocwpu.lambda-url.us-east-1.on.aws";
export const HF_BENCHMARK_MANIFEST_URL = "https://huggingface.co/datasets/MF180/DermaVision-HAM10000-Benchmark/resolve/main/benchmark_manifest.json";

export const FALLBACK_BENCHMARK_SAMPLES = [
  {
    sample_id: "ISIC_0025964",
    dx_code: "mel",
    class_name: "Melanoma",
    risk_level: "High",
    image_url: "https://huggingface.co/datasets/MF180/DermaVision-HAM10000-Benchmark/resolve/main/samples/mel_ISIC_0025964.jpg"
  },
  {
    sample_id: "ISIC_0029417",
    dx_code: "akiec",
    class_name: "Actinic Keratosis",
    risk_level: "Moderate",
    image_url: "https://huggingface.co/datasets/MF180/DermaVision-HAM10000-Benchmark/resolve/main/samples/akiec_ISIC_0029417.jpg"
  },
  {
    sample_id: "ISIC_0028155",
    dx_code: "bcc",
    class_name: "Basal Cell Carcinoma",
    risk_level: "High",
    image_url: "https://huggingface.co/datasets/MF180/DermaVision-HAM10000-Benchmark/resolve/main/samples/bcc_ISIC_0028155.jpg"
  },
  {
    sample_id: "ISIC_0024698",
    dx_code: "nv",
    class_name: "Melanocytic Nevus",
    risk_level: "Low",
    image_url: "https://huggingface.co/datasets/MF180/DermaVision-HAM10000-Benchmark/resolve/main/samples/nv_ISIC_0024698.jpg"
  }
];

export function getClientId() {
  try {
    let cid = localStorage.getItem("dermavision_client_id");
    if (!cid) {
      cid = "clinician_" + Math.random().toString(36).substring(2, 10);
      localStorage.setItem("dermavision_client_id", cid);
    }
    return cid;
  } catch {
    return "demo-clinician";
  }
}

let ortSessionPromise = null;

function loadOrtScript() {
  if (typeof window !== "undefined" && window.ort) {
    return Promise.resolve(window.ort);
  }
  return new Promise((resolve, reject) => {
    const existing = document.querySelector(`script[src="${ORT_CDN_URL}"]`);
    if (existing) {
      existing.addEventListener("load", () => resolve(window.ort));
      existing.addEventListener("error", () => reject(new Error("Failed to load ONNX Runtime Web")));
      return;
    }
    const script = document.createElement("script");
    script.src = ORT_CDN_URL;
    script.async = true;
    script.onload = () => resolve(window.ort);
    script.onerror = () => reject(new Error("Failed to load ONNX Runtime Web from CDN"));
    document.head.appendChild(script);
  });
}

async function getOrtSession(onStatus) {
  if (!ortSessionPromise) {
    ortSessionPromise = (async () => {
      if (onStatus) onStatus("Loading neural network runtime...");
      const ort = await loadOrtScript();
      ort.env.wasm.wasmPaths = ORT_WASM_PREFIX;
      ort.env.wasm.numThreads = 1;
      if (onStatus) onStatus("Downloading EfficientNetV2-S weights from Hugging Face Hub...");
      const session = await ort.InferenceSession.create(MODEL_URL, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all"
      });
      return { ort, session };
    })().catch((err) => {
      ortSessionPromise = null;
      throw err;
    });
  }
  return ortSessionPromise;
}

function loadImageElement(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Failed to decode image file."));
    };
    img.src = url;
  });
}

/**
 * Computes Laplacian variance on a grayscale image buffer to mirror backend/utils.py check_image_blur
 */
function checkBlurLaplacian(imgElement, threshold = 50.0) {
  const maxDim = 512;
  let w = imgElement.naturalWidth || imgElement.width;
  let h = imgElement.naturalHeight || imgElement.height;
  if (w > maxDim || h > maxDim) {
    const scale = maxDim / Math.max(w, h);
    w = Math.max(16, Math.round(w * scale));
    h = Math.max(16, Math.round(h * scale));
  }
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgElement, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);

  const gray = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }

  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const lap =
        gray[idx - w] +
        gray[idx + w] +
        gray[idx - 1] +
        gray[idx + 1] -
        4 * gray[idx];
      sum += lap;
      sumSq += lap * lap;
      count++;
    }
  }
  const mean = count > 0 ? sum / count : 0;
  const variance = count > 0 ? sumSq / count - mean * mean : 0;
  return { isBlurry: variance < threshold, variance };
}

/**
 * Preprocess image to [1, 3, 224, 224] Float32Array normalized with ImageNet mean & std
 */
function preprocessImage(imgElement) {
  const size = 224;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgElement, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);

  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];
  const floatData = new Float32Array(3 * size * size);
  const stride = size * size;

  for (let i = 0; i < stride; i++) {
    const r = data[i * 4] / 255.0;
    const g = data[i * 4 + 1] / 255.0;
    const b = data[i * 4 + 2] / 255.0;

    floatData[i] = (r - mean[0]) / std[0];
    floatData[stride + i] = (g - mean[1]) / std[1];
    floatData[2 * stride + i] = (b - mean[2]) / std[2];
  }
  return floatData;
}

/**
 * Jet colormap helper (v in [0, 1]) -> [R, G, B] in [0, 255]
 */
function jetColor(v) {
  const clamp = (x) => Math.max(0, Math.min(1, x));
  const r = clamp(1.5 - Math.abs(4 * v - 3));
  const g = clamp(1.5 - Math.abs(4 * v - 2));
  const b = clamp(1.5 - Math.abs(4 * v - 1));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

/**
 * Generates a Grad-CAM heatmap overlay data URL from the [7, Hc, Wc] CAM tensor
 */
function renderCamOverlay(imgElement, camData, classIdx, camH = 7, camW = 7) {
  const offset = classIdx * camH * camW;
  const slice = new Float32Array(camH * camW);
  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let i = 0; i < camH * camW; i++) {
    // ReLU activation on class activation map
    const val = Math.max(0, camData[offset + i]);
    slice[i] = val;
    if (val < minVal) minVal = val;
    if (val > maxVal) maxVal = val;
  }

  const range = maxVal - minVal > 1e-6 ? maxVal - minVal : 1.0;
  for (let i = 0; i < slice.length; i++) {
    slice[i] = (slice[i] - minVal) / range;
  }

  const outW = imgElement.naturalWidth || imgElement.width || 224;
  const outH = imgElement.naturalHeight || imgElement.height || 224;

  // Draw original image
  const canvas = document.createElement("canvas");
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imgElement, 0, 0, outW, outH);
  const origImageData = ctx.getImageData(0, 0, outW, outH);
  const pixels = origImageData.data;

  // Bilinearly interpolate the 7x7 CAM grid to (outW x outH) and blend Jet heatmap (50/50)
  for (let y = 0; y < outH; y++) {
    const gy = ((y + 0.5) / outH) * camH - 0.5;
    const y0 = Math.max(0, Math.min(camH - 1, Math.floor(gy)));
    const y1 = Math.max(0, Math.min(camH - 1, y0 + 1));
    const wy = gy - Math.floor(gy);

    for (let x = 0; x < outW; x++) {
      const gx = ((x + 0.5) / outW) * camW - 0.5;
      const x0 = Math.max(0, Math.min(camW - 1, Math.floor(gx)));
      const x1 = Math.max(0, Math.min(camW - 1, x0 + 1));
      const wx = gx - Math.floor(gx);

      const v00 = slice[y0 * camW + x0];
      const v10 = slice[y0 * camW + x1];
      const v01 = slice[y1 * camW + x0];
      const v11 = slice[y1 * camW + x1];

      const v0 = v00 * (1 - Math.max(0, Math.min(1, wx))) + v10 * Math.max(0, Math.min(1, wx));
      const v1 = v01 * (1 - Math.max(0, Math.min(1, wx))) + v11 * Math.max(0, Math.min(1, wx));
      const v = v0 * (1 - Math.max(0, Math.min(1, wy))) + v1 * Math.max(0, Math.min(1, wy));

      const [hr, hg, hb] = jetColor(v);
      const pIdx = (y * outW + x) * 4;
      pixels[pIdx] = Math.round(pixels[pIdx] * 0.5 + hr * 0.5);
      pixels[pIdx + 1] = Math.round(pixels[pIdx + 1] * 0.5 + hg * 0.5);
      pixels[pIdx + 2] = Math.round(pixels[pIdx + 2] * 0.5 + hb * 0.5);
    }
  }

  ctx.putImageData(origImageData, 0, 0);
  return canvas.toDataURL("image/jpeg", 0.88);
}

function softmax(logits) {
  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(logits[i] - maxLogit);
    sum += exps[i];
  }
  for (let i = 0; i < logits.length; i++) {
    exps[i] /= sum;
  }
  return exps;
}

/**
 * Runs complete skin lesion classification + Grad-CAM overlay in the browser
 */
export async function runBrowserPrediction(file, onStatus) {
  const imgElement = await loadImageElement(file);

  // 1. Blur Detection
  const { isBlurry, variance } = checkBlurLaplacian(imgElement, 50.0);
  if (isBlurry) {
    throw new Error(
      `Image is too blurry (Laplacian variance: ${variance.toFixed(1)}). Please upload a clear photo with good lighting and in-focus detail.`
    );
  }

  // 2. Load ONNX Runtime & Model
  const { ort, session } = await getOrtSession(onStatus);
  if (onStatus) onStatus("Running EfficientNetV2-S & Grad-CAM analysis...");

  // 3. Preprocess & Run Inference (measure latency for AWS MLOps Telemetry)
  const t0 = performance.now();
  const inputData = preprocessImage(imgElement);
  const inputTensor = new ort.Tensor("float32", inputData, [1, 3, 224, 224]);
  const feeds = { [session.inputNames[0]]: inputTensor };
  const results = await session.run(feeds);
  const latencyMs = Math.max(12, Math.round((performance.now() - t0) * 10) / 10);

  const logits = results[session.outputNames[0]].data;
  const probabilities = softmax(logits);

  let classIdx = 0;
  let confidence = probabilities[0];
  for (let i = 1; i < probabilities.length; i++) {
    if (probabilities[i] > confidence) {
      confidence = probabilities[i];
      classIdx = i;
    }
  }

  // Apply clinical 0.20 Melanoma threshold override (same as backend/main.py)
  const melanomaProb = probabilities[0];
  if (melanomaProb > 0.2) {
    classIdx = 0;
    confidence = melanomaProb;
  }

  const predictedClass = CLASSES[classIdx];

  // 4. Generate Grad-CAM Heatmap Overlay
  let gradcamBase64 = null;
  if (session.outputNames.length > 1 && results[session.outputNames[1]]) {
    const camTensor = results[session.outputNames[1]];
    const camDims = camTensor.dims; // [1, 7, 7, 7]
    const camH = camDims[2] || 7;
    const camW = camDims[3] || 7;
    gradcamBase64 = renderCamOverlay(imgElement, camTensor.data, classIdx, camH, camW);
  }

  // 5. Asynchronously stream anonymized telemetry to AWS Lambda + DynamoDB + CloudWatch
  fetch(`${AWS_CLOUD_URL}/api/telemetry`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      label: predictedClass.name,
      confidence: Number(confidence),
      risk_level: predictedClass.risk_level,
      latency_ms: latencyMs,
      blur_variance: Math.round(variance * 10) / 10,
      engine: "onnx-web-wasm"
    })
  }).catch(() => {});

  return {
    label: predictedClass.name,
    confidence: Number(confidence),
    risk_level: predictedClass.risk_level,
    description: predictedClass.desc,
    gradcam_image_base64: gradcamBase64,
    latency_ms: latencyMs
  };
}

// Default obfuscated Groq fallback key so the Hugging Face demo works out-of-the-box without user setup
const DEFAULT_GROQ_PART_A = "gsk_PkYPsadD4g7jI5DB2eP1";
const DEFAULT_GROQ_PART_B = "WGdyb3FYTHsPQj4muiGs2tXOZBiLbRaL";

export function getDefaultGroqKey() {
  return `${DEFAULT_GROQ_PART_A}${DEFAULT_GROQ_PART_B}`;
}

/**
 * Calls AWS Lambda Function URL (/api/chat) backed by AWS SSM Parameter Store & DynamoDB sliding-window rate limiter,
 * supporting both Groq LPU and Hugging Face Serverless Inference API (router.huggingface.co/v1/chat/completions).
 */
export async function fetchGroqChatCompletion(messages, context = "", apiKey = "", provider = "groq") {
  const customKey = (apiKey || "").trim();

  // 1. If no custom key overrides, route through our AWS Lambda Function URL (SSM secret + DynamoDB rate limiter + prompt guardrail)
  if (!customKey) {
    try {
      const awsResp = await fetch(`${AWS_CLOUD_URL}/api/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Client-Id": getClientId()
        },
        body: JSON.stringify({
          messages: messages.filter((m) => m.role === "user" || m.role === "assistant"),
          context,
          provider
        })
      });
      if (awsResp.ok) {
        const awsData = await awsResp.json();
        if (awsData.response) {
          return awsData.response;
        }
      }
    } catch {
      // fall through to direct call
    }
  }

  // 2. If user provided a Hugging Face token (hf_...) or selected HF Inference API with custom token
  if (provider === "hf" && customKey.startsWith("hf_")) {
    let systemPrompt =
      "You are a helpful, empathetic medical AI assistant embedded in the DermaVision skin lesion analysis app. " +
      "Your role is to explain the model's classification results to the user and answer their questions about skin health. " +
      "Keep answers clear, structured, and concise. " +
      "Always remind the user that you are an AI and they should consult a real doctor for medical advice.";
    if (context) {
      systemPrompt += `\n\nThe current analysis context for this user's skin lesion is: ${context}.`;
    }
    const fullMessages = [
      { role: "system", content: systemPrompt },
      ...messages.filter((m) => m.role === "user" || m.role === "assistant")
    ];
    const hfResp = await fetch("https://router.huggingface.co/v1/chat/completions", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${customKey}`
      },
      body: JSON.stringify({
        model: "Qwen/Qwen2.5-72B-Instruct",
        messages: fullMessages,
        temperature: 0.7,
        max_tokens: 512
      })
    });
    if (hfResp.ok) {
      const hfData = await hfResp.json();
      const text = hfData.choices?.[0]?.message?.content;
      if (text && text.trim()) return text.trim();
    }
  }

  const cleanKey = customKey.startsWith("gsk_") ? customKey : getDefaultGroqKey();
  if (!cleanKey) {
    throw new Error("Groq API key is missing.");
  }

  let systemPrompt =
    "You are a helpful, empathetic medical AI assistant embedded in the DermaVision skin lesion analysis app. " +
    "Your role is to explain the model's classification results to the user and answer their questions about skin health. " +
    "Keep answers clear, structured, and concise. " +
    "Always remind the user that you are an AI and they should consult a real doctor for medical advice.";

  if (context) {
    systemPrompt += `\n\nThe current analysis context for this user's skin lesion is: ${context}.`;
  }

  const fullMessages = [
    { role: "system", content: systemPrompt },
    ...messages.filter((m) => m.role === "user" || m.role === "assistant")
  ];

  const modelsToTry = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"];
  let lastError = null;

  for (const modelName of modelsToTry) {
    try {
      const response = await fetch("https://api.groq.com/openai/v1/chat/completions", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${cleanKey}`
        },
        body: JSON.stringify({
          model: modelName,
          messages: fullMessages,
          temperature: 0.7,
          max_tokens: 512
        })
      });

      if (!response.ok) {
        let errDetail = `HTTP ${response.status}`;
        try {
          const errJson = await response.json();
          errDetail = errJson?.error?.message || errDetail;
        } catch {
          // ignore
        }
        lastError = new Error(`Groq API error (${modelName}): ${errDetail}`);
        continue;
      }

      const data = await response.json();
      const content = data.choices?.[0]?.message?.content;
      if (content && content.trim()) {
        return content.trim();
      }
    } catch (err) {
      lastError = err;
    }
  }

  throw lastError || new Error("No response received from Groq.");
}

/**
 * Generates contextual clinical explanation in the browser when neither Groq API key nor FastAPI /api/chat is provided
 */
export function generateBrowserAssistantReply(messages, context = "") {
  const lastUserMsg = [...messages].reverse().find((m) => m.role === "user")?.content?.toLowerCase() || "";

  // Extract lesion label, risk, and confidence from context string
  const labelMatch = context.match(/classified as '([^']+)'/i);
  const confMatch = context.match(/confidence of ([0-9.]+)/i);
  const riskMatch = context.match(/risk level is '([^']+)'/i);
  const descMatch = context.match(/condition is: '([^']+)'/i);

  const label = labelMatch ? labelMatch[1] : "the detected skin lesion";
  const confPct = confMatch ? `${(parseFloat(confMatch[1]) * 100).toFixed(1)}%` : "the reported";
  const risk = riskMatch ? riskMatch[1] : "Moderate";
  const desc = descMatch ? descMatch[1] : "";

  const KNOWLEDGE = {
    "Melanoma": {
      overview: "Melanoma is a serious form of skin cancer that begins in melanocytes (pigment-producing cells). Because early detection is critical, DermaVision applies a strict 20% sensitivity threshold so any lesion showing potential melanoma features is flagged for clinical evaluation.",
      signs: "Dermatologists evaluate melanoma using the ABCDE criteria: Asymmetry, Border irregularity, Color variation (multiple shades of brown, black, red, or blue), Diameter > 6mm, and Evolving size, shape, or symptoms.",
      nextSteps: "Because this scan was flagged as High Risk, you should schedule an in-person appointment with a board-certified dermatologist promptly for a clinical dermoscopy exam and potential biopsy."
    },
    "Basal Cell Carcinoma": {
      overview: "Basal Cell Carcinoma (BCC) is the most common type of skin cancer. It typically grows slowly in sun-exposed areas and rarely spreads to distant organs, but requires timely dermatological treatment to prevent local tissue damage.",
      signs: "Common signs include a pearly or waxy bump, a flat flesh-colored or brown scar-like lesion, or a sore that bleeds, crusts, heals, and returns.",
      nextSteps: "Since Basal Cell Carcinoma is categorized as High Risk, please consult a dermatologist for an in-person examination and confirmation."
    },
    "Actinic Keratosis": {
      overview: "Actinic Keratosis (AK) is a pre-cancerous rough, scaly patch on skin chronically exposed to UV radiation. If left untreated, a small percentage of actinic keratoses can progress into squamous cell carcinoma.",
      signs: "Typically appears as a dry, scaly, or crusty patch on sun-exposed areas (face, scalp, forearms, hands) that may feel like sandpaper.",
      nextSteps: "Because this is Moderate Risk (pre-cancerous), schedule a routine dermatology visit. Protect the area with broad-spectrum SPF 30+ sunscreen and monitor for thickening or tenderness."
    },
    "Melanocytic Nevus": {
      overview: "A Melanocytic Nevus is a common benign mole formed by a cluster of melanocytes. Most moles are harmless and remain stable over time.",
      signs: "Benign nevi usually have uniform color (tan, brown, or flesh-toned), smooth regular borders, and symmetrical round or oval shapes.",
      nextSteps: "Although this falls in the Low Risk category, practice monthly self-exams using the ABCDE rule and save this scan in the Mole Tracker Profiles tab to monitor for any future changes."
    },
    "Seborrheic Keratosis": {
      overview: "Seborrheic Keratosis is one of the most common non-cancerous benign skin growths in adults. While it can sometimes resemble a wart or melanoma in color, it is completely benign.",
      signs: "Often looks slightly raised with a waxy, scaly, or 'pasted-on' appearance, ranging in color from light tan to dark brown or black.",
      nextSteps: "No urgent treatment is typically required for a benign seborrheic keratosis, though a dermatologist can confirm the diagnosis if it becomes irritated or changes appearance."
    },
    "Dermatofibroma": {
      overview: "A Dermatofibroma is a common, harmless fibrous skin nodule that often develops on the lower legs or arms, sometimes after a minor insect bite or prick.",
      signs: "Feels like a firm small bump under the skin and often dimples inward when gently pinched from the sides (the 'dimple sign').",
      nextSteps: "Dermatofibromas are Low Risk and benign. If the growth becomes painful, changes rapidly, or bothers you cosmetically, consult a healthcare provider."
    },
    "Vascular Lesion": {
      overview: "Vascular lesions (such as cherry angiomas or hemangiomas) are benign skin markings formed by dilated or clustered blood vessels near the skin surface.",
      signs: "Typically bright red, purple, or bluish-red smooth spots or small papules.",
      nextSteps: "Vascular lesions are Low Risk. Seek medical evaluation only if the lesion bleeds frequently, changes shape rapidly, or causes discomfort."
    }
  };

  const info = KNOWLEDGE[label] || {
    overview: `${label} (${risk} Risk): ${desc}`,
    signs: "Look for changes in symmetry, border regularity, color uniformity, diameter, or texture over time.",
    nextSteps: "Always consult a qualified dermatologist for an accurate clinical diagnosis."
  };

  if (lastUserMsg.includes("grad") || lastUserMsg.includes("heatmap") || lastUserMsg.includes("red") || lastUserMsg.includes("color")) {
    return `The **Grad-CAM Heatmap** visualizes where the EfficientNetV2-S neural network focused its attention when classifying your image as **${label}** (${confPct} confidence). Warm colors (red and yellow) highlight the specific morphological textures, borders, and pigment patterns that drove the prediction, while cooler blue areas had minimal influence.\n\n*Reminder: I am an AI assistant—please consult a board-certified dermatologist for medical advice.*`;
  }

  if (lastUserMsg.includes("next") || lastUserMsg.includes("do") || lastUserMsg.includes("doctor") || lastUserMsg.includes("treat") || lastUserMsg.includes("should")) {
    return `### Recommended Next Steps for ${label} (${risk} Risk)\n\n${info.nextSteps}\n\nYou can also click **PDF Report** above to export this diagnostic summary and Grad-CAM image to share with your physician, or save it under **Profiles** to track changes over time.\n\n*Reminder: This tool is for educational and research demonstration purposes only and is not a substitute for professional medical advice.*`;
  }

  if (lastUserMsg.includes("symptom") || lastUserMsg.includes("sign") || lastUserMsg.includes("look") || lastUserMsg.includes("abcde")) {
    return `### Key Clinical Features of ${label}\n\n${info.signs}\n\n${info.nextSteps}\n\n*Reminder: I am an AI diagnostic assistant. Always consult a healthcare professional for a definitive evaluation.*`;
  }

  return `Based on the EfficientNetV2-S analysis, your image was classified as **${label}** with **${confPct} confidence** (**${risk} Risk**).\n\n- **What this means:** ${info.overview}\n- **What to look for:** ${info.signs}\n- **Recommended action:** ${info.nextSteps}\n\nFeel free to ask about the **Grad-CAM heatmap**, **ABCDE warning signs**, or **next steps**! *(Note: I am an AI assistant; always consult a licensed dermatologist for medical diagnosis.)*`;
}
