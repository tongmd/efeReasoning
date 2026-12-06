#!/usr/bin/env node
// Concept-figure generation via an OpenAI-compatible image API.
const fs = require('fs');
const path = require('path');

const outDir = path.join(__dirname, '..', 'paper', 'figures');
fs.mkdirSync(outDir, { recursive: true });
const endpointBase = (process.env.OPENAI_BASE_URL || 'https://api.openai.com/v1').replace(/\/$/, '');
const endpoint = process.env.OPENAI_IMAGE_API || `${endpointBase}/images/generations`;
// IMG_API_KEYS: comma-separated fallback keys; defaults to OPENAI_API_KEY.
const apiKeys = (process.env.IMG_API_KEYS || process.env.OPENAI_API_KEY || '').split(',').filter(Boolean);
if (!apiKeys.length) { console.error('no API key'); process.exit(1); }
const models = (process.env.IMG_MODELS || 'gpt-image-1,gpt-image-2').split(',');

const baseStyle = [
  'Use case: ICLR paper conceptual figure.',
  'Create a clean publication-quality academic diagram on a pure white background.',
  'Flat vector-like style rendered as high-resolution PNG. Bold outlines (3-5px), compact rectangular boxes, thick arrows.',
  'Semantic colors: blue for the world model / imagination, red for pragmatic goal term, orange for epistemic uncertainty term, green for the halting controller decision, gray for alternatives.',
  'Large bold sans-serif labels, few words per label, never a sentence. No in-figure title, no title banner.',
  'Avoid: photorealism, robots, mascots, gradients, drop shadows, 3D, dark background, watermarks, dense paragraphs, code, misspelled labels.',
].join('\n');

const jobs = [
  {
    out: 'fig0_teaser.png',
    size: '1536x1024',
    prompt: `${baseStyle}
Diagram content: a planning loop on a learned latent world model, read left to right.
Left: a small blue box "world model" with a dashed thought-bubble region above it labeled "imagined futures" containing 3 diverging trajectory arrows, one of them wavy and orange labeled "uncertain".
Middle: a cost box combining two stacked terms: red term "distance to goal" and orange term "uncertainty (beta)", joined by a plus-minus symbol.
Right: a green circular controller with a dial labeled "delta EFE" and two exits: a looping arrow back to the imagination region labeled "think more" and a straight arrow out labeled "stop, act".
Under the controller a tiny sparkline of a descending curve that flattens, with a red dot at the flattening point.
The phrase WORLD MODEL must appear exactly once in the whole image. Every label appears exactly once.`,
  },
  {
    out: 'fig0_blindspot.png',
    size: '1536x1024',
    prompt: `${baseStyle}
Diagram content: a two-axis chart motif illustrating hidden over-optimization, drawn as flat vector art.
A single horizontal axis labeled ITERATIONS. The vertical axis is a plain line with NO label and NO text. Two curves: a red curve labeled COST that keeps sloping downward across the ENTIRE width, still clearly descending at the far right edge, never flat; a gray dashed curve labeled SUCCESS rising then bending downward after a vertical dotted line.
An orange curve labeled UNCERTAINTY starting flat and drifting upward after the same vertical dotted line.
The region right of the dotted line is lightly hatched. A small magnifier icon over the hatched region.
The ONLY words in the image: ITERATIONS, COST, SUCCESS, UNCERTAINTY. Each of these four words appears exactly once in the whole image. The word ITERATIONS appears only under the horizontal axis, never beside the vertical axis. Absolutely no other words.`,
  },
  {
    out: 'fig0_roles.png',
    size: '1536x1024',
    prompt: `${baseStyle}
Diagram content: three side-by-side panels showing three uses of the same orange uncertainty signal, each panel a compact schematic over a small gray map motif with a hatched danger region.
Panel 1: an arrow pulled INTO the hatched region; a big red X mark below. The ONLY text in this panel: the word SEEK.
Panel 2: an arrow steering AROUND the hatched region through a safe corridor; a big green check mark below. The ONLY text in this panel: the word AVOID.
Panel 3: the orange signal feeding a green gauge dial that gates a circular loop of arrows; a big green check mark below. The ONLY text in this panel: the word STOP.
Absolutely no other words anywhere in the image. Panels separated by thin gray dividers.`,
  },
];

async function gen(job, apiKey, model) {
  const body = { model, prompt: job.prompt, size: job.size, quality: 'high', n: 1 };
  const res = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${apiKey}` },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${job.out}: HTTP ${res.status} ${(await res.text()).slice(0, 300)}`);
  const data = await res.json();
  const item = data.data && data.data[0];
  let buf;
  if (item.b64_json) buf = Buffer.from(item.b64_json, 'base64');
  else if (item.url) buf = Buffer.from(await (await fetch(item.url)).arrayBuffer());
  else throw new Error(`${job.out}: no image in response`);
  fs.writeFileSync(path.join(outDir, job.out), buf);
  console.log(`OK ${job.out} (${buf.length} bytes)`);
}

(async () => {
  for (const job of jobs.filter(j => !process.argv[2] || j.out.includes(process.argv[2]))) {
    let done = false;
    for (let attempt = 1; attempt <= 4 && !done; attempt++) {
      for (const model of models) {
        for (let ki = 0; ki < apiKeys.length && !done; ki++) {
          try { await gen(job, apiKeys[ki], model); done = true; }
          catch (e) { console.error(`a${attempt} ${model} k${ki}: ${e.message.slice(0, 110)}`); await new Promise(r => setTimeout(r, 8000)); }
        }
        if (done) break;
      }
    }
    if (!done) process.exitCode = 1;
  }
})();
