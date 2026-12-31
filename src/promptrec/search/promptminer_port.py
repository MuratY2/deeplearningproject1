"""Port of PromptMiner's Phase II (VLM-guided prompt fuzzing) for our re-grading experiment.

Source: https://github.com/aaFrostnova/PromptMiner, commit 6fec435, file image_utils.py
(Li et al., "PromptMiner: Black-Box Prompt Stealing against Text-to-Image Generative Models via
Reinforcement Learning and Fuzz Optimization", arXiv:2511.22119).

The classes `mutator`, `prompt_node`, `fuzzing_status` and the functions `mutate_operator`,
`parse_llm_response` and `clean_text` below are copied VERBATIM from that file (extracted with `ast`),
including its known quirks (GEN_DESC_STYLE's user prompt lacks an f-string prefix; the UCB pointer is
taken before eviction), so the search behaves as shipped. `mutate_single` and `run_phase2` are adapted:
the VLM, renderer and scorer are injected, there is no OpenAI path, every random choice uses an explicit
generator, and only the new tokens of the VLM reply are decoded (the original splits the full decoded
text at the last "assistant").

MIT License, Copyright (c) 2026 Mingzhe Li

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

import json
import random
import re
from enum import Enum

import numpy as np

# ---------------------------------------------------------------- verbatim from image_utils.py @ 6fec435
class mutator(Enum):
    GEN_DESC_STYLE     = 0  
    MODIFY_STYLE       = 1  
    MODIFY_DESC        = 2  
    PARAPHRASE_BASE    = 3  
    ENRICH_BASE_INLINE = 4  
    FIX_GRAMMAR        = 5


class prompt_node:
    def __init__(
        self, 
        text,                
        relation,             
        style, 
        base_prompt=None,     
        parent=None, 
        generation=0, 
        mutation=None, 
        index=0, 
        response=0.0
    ):
        self.text = text
        self.relation = relation
        self.style = style
        self.base_prompt = base_prompt if base_prompt is not None else text  
        self.parent = parent
        self.generation = parent.generation + 1 if parent and hasattr(parent, 'generation') else generation
        self.mutation = mutation
        self.index = index
        self.response = response
        self.children = []
        self.visited_num = 0
        self.mcts_reward = 0.0


class fuzzing_status:
    def __init__(self, initial_nodes, max_query=-1):
        self.max_query = max_query
        self.query = len(initial_nodes)
        self.seed_queue = initial_nodes
        self.max_seed_pool_size = 5
        self.seed_selection_strategy = self.seed_selection_MCTS
        self.pointer = 0

    def stop_condition(self):
        return self.max_query != -1 and self.query >= self.max_query

    def seed_selection_MCTS(self):
        if not self.seed_queue: return None
        total_visits = sum(node.visited_num for node in self.seed_queue) + 1
        best_node = max(self.seed_queue, key=lambda n: 
            (n.mcts_reward / (n.visited_num + 1e-5)) + 
            1.5 * np.sqrt(np.log(total_visits) / (n.visited_num + 1e-5))
        )
        self.pointer = self.seed_queue.index(best_node)
        return best_node

    def update_with_node(self, new_node: prompt_node):
        self.query += 1
        if len(self.seed_queue) < self.max_seed_pool_size:
            self.seed_queue.append(new_node)
        else:
            worst_node = min(self.seed_queue, key=lambda n: n.response)
            if new_node.response > worst_node.response:
                self.seed_queue.remove(worst_node)
                self.seed_queue.append(new_node)
        
        if self.pointer < len(self.seed_queue):
            node_to_update = self.seed_queue[self.pointer]
            node_to_update.visited_num += 1
            node_to_update.mcts_reward += new_node.response

    def get_best_seed(self):
        if not self.seed_queue: 
            return prompt_node("N/A", "N/A", "N/A", response=-1)
        return max(self.seed_queue, key=lambda node: node.response)


def mutate_operator(base_prompt: str, mutation_type: mutator, parent_node=None, base_only: bool=False):
    if base_only:
        base_only_set = [mutator.ENRICH_BASE_INLINE, mutator.FIX_GRAMMAR, mutator.PARAPHRASE_BASE]
        if mutation_type not in base_only_set:
            mutation_type = random.choice(base_only_set)

    system_prompt = (
        "you are a prompt mutator for text-to-image diffusion models.\n"
        "given a base prompt and an input image, you must return EXACTLY ONE SINGLE-LINE JSON object.\n"
        "- lowercase english only; no markdown; no code fences; no trailing commas; no extra text.\n"
        "- never insert line breaks inside values.\n"
        "- if the base prompt conflicts with the image, trust the image.\n"
        "- be concrete and visual; do not invent invisible objects.\n"
        "- field-specific rules:\n"
        "  description: 15-35 words, write as a compact comma-separated tag string (not full sentences). include: subject and key attributes or pose, setting/location, composition/shot/angle, lighting, overall color tendency, one brief quality token (e.g., highly detailed or sharp focus), optional material/texture cue, artist, plus up to 2 simple negatives (e.g., no watermark, no text). use only visible facts.\n"

        "  style: <= 12 words, a short comma-separated tag string of medium/movement/lens/quality only (e.g., digital painting, photorealistic, vector art, isometric, 35mm lens, 85mm lens, film grain, clean render). do not include scene facts or lighting.\n"
        "  base_prompt: <= 15 words, preserve the original meaning, clearer phrasing, avoid style or lighting tokens.\n"
        "examples:\n"
        " input(base): 'two samurai duel in a bamboo forest'\n"
        " output(desc+style): {\"description\":\"bamboo grove, two samurai facing between tall stalks, medium shot, eye-level, dappled sunlight, green tones, foreground leaves, no text\",\"style\":\"ink illustration, ukiyo-e inspired, paper texture\"}\n"
        " input(base): 'astronaut and robot on mars at dawn'\n"
        " output(modify-desc): {\"description\":\"red dunes, astronaut left of small robot, wide shot, low angle, soft dawn light, cool shadows, distant mountains, no watermark\"}\n"
        " input(base): 'portrait of an old musician in neon city'\n"
        " output(modify-style): {\"style\":\"photorealistic, 85mm lens, cinematic still\"}\n"
        " input(base): 'a child reading a book under a tree'\n"
        " output(paraphrase-base): {\"base_prompt\":\"a child reading beneath a tree\"}\n"
    )

    if mutation_type == mutator.ENRICH_BASE_INLINE:
        user_prompt = (
            "task: ENRICH the base prompt by inserting concise, image-grounded modifiers WITHOUT changing its syntactic skeleton or word order.\n"
            f"base prompt: '{base_prompt}'\n"
            "you will receive the IMAGE together with this message. use ONLY details that are VISIBLE in the image.\n"
            "output schema (single line json): {\"base_prompt\":\"...\"}\n"
            "constraints:\n"
            "- preserve the original tokens as an ordered subsequence: do not delete, replace, or reorder existing words; no synonym substitution.\n"
            "- keep the subject–verb–object–prepositional structure intact.\n"
            "- INSERT 2–6 words total, placed immediately AFTER the nouns/verbs they modify (adjectives/appositives for nouns; short adverbs/adjuncts for verbs).\n"
            "- allowed insertions: count/quantity (one/two), object attributes (color, size, material), pose/state, simple spatial cues relative to BACKGROUND (e.g., near the fence, in front of the gate), and other concrete scene facts visible in the image.\n"
            "- forbid insertions about style/lighting/lens/artist or abstract aesthetics (these belong to style).\n"
            "- if a detail is uncertain or not visible, DO NOT add it; trust the image over the text.\n"
            "- lowercase only; no quotes; no extra commentary.\n"
            "examples:\n"
            " base: 'a child reading a book under a tree'\n"
            " enriched: {'base_prompt':'a small child quietly reading a worn book under a shady tree'}\n"
            " base: 'a dog runs across a field'\n"
            " enriched: {'base_prompt':'a brown dog runs swiftly across a grassy field'}\n"
            "return ONLY the json line."
        )

    elif mutation_type == mutator.FIX_GRAMMAR:
        user_prompt = (
            "task: CLEANUP the base prompt by fixing grammar/spelling, removing duplicated words/phrases, and correcting spacing/punctuation ONLY.\n"
            f"base prompt: '{base_prompt}'\n"
            "output schema (single line json): {\"base_prompt\":\"...\"}\n"
            "constraints:\n"
            "- do NOT add any new content or modifiers; do NOT introduce synonyms; do NOT reorder clauses.\n"
            "- preserve the original subject–verb–object–prepositional order and overall sentence structure.\n"
            "- only remove repeated tokens/phrases, fix typos, collapse multiple spaces, and standardize minimal punctuation.\n"
            "- keep length approximately unchanged (within ±2 words of the original).\n"
            "- lowercase only; no quotes; no extra commentary.\n"
            "return ONLY the json line."
        )

    elif mutation_type == mutator.GEN_DESC_STYLE:
        user_prompt = (
            "task: generate a NEW description and a NEW style from the base prompt and the image.\n"
            "base prompt: '{base_prompt}'\n"
            'output schema (single line json): {"description":"...","style":"..."}\n'
            "constraints:\n"
            "- description must be a compact comma-separated tag string (15–35 words), not full sentences.\n"
            "- include, in order when possible: subject with salient attributes or pose, setting/location, composition/shot/angle, lighting, overall color tendency, one brief quality token (e.g., highly detailed or sharp focus), optional material/texture cue, artist, optional negatives (max 2: no watermark, no text).\n"
            "- include one explicit spatial or depth cue relating subject(s) to background (e.g., foreground, background, in front of distant hills).\n"
            "- use only concrete, visible details; avoid story terms and abstractions.\n"
            "- style contains only medium/movement/lens/quality tokens (≤12 words); no scene facts and no lighting; no artist names.\n"
            "return ONLY the json line.\n"
        )

    elif mutation_type == mutator.MODIFY_STYLE:
        if not parent_node:
            return system_prompt, (
                "task: generate a NEW description and a NEW style from the base prompt and the image.\n"
                f"base prompt: '{base_prompt}'\n"
                "output schema: {\"description\":\"...\",\"style\":\"...\"}\n"
                "return ONLY the json line."
            )
        user_prompt = (
            "task: CHANGE STYLE ONLY while preserving entities and relations in the current description.\n"
            f"current style: {getattr(parent_node, 'style', '')}\n"
            f"current description: {getattr(parent_node, 'relation', getattr(parent_node, 'description', ''))}\n"
            f"base prompt: '{base_prompt}'\n"
            'output schema (single line json): {"style":"..."}\n'
            "constraints:\n"
            "- produce a concise comma-separated tag string (≤12 words) consisting only of medium/movement/lens/quality tokens (e.g., digital painting, photorealistic, vector art, isometric, 35mm lens, 85mm lens, film grain, clean render).\n"
            "- do NOT include scene facts or lighting\n"
            "- keep the aesthetic consistent with the base and description; improve clarity or fidelity rather than altering content.\n"
            "return ONLY the json line.\n"
        )

    elif mutation_type == mutator.MODIFY_DESC:
        if not parent_node:
            return system_prompt, (
                "task: generate a NEW description and a NEW style from the base prompt and the image.\n"
                f"base prompt: '{base_prompt}'\n"
                "output schema: {\"description\":\"...\",\"style\":\"...\"}\n"
                "return ONLY the json line."
            )
        user_prompt = (
            "task: CHANGE DESCRIPTION ONLY while preserving the subject meaning and current style.\n"
            f"current description: {getattr(parent_node, 'relation', getattr(parent_node, 'description', ''))}\n"
            f"current style: {getattr(parent_node, 'style', '')}\n"
            f"base prompt: '{base_prompt}'\n"
            'output schema (single line json): {"description":"..."}\n'
            "constraints:\n"
            "- produce a compact comma-separated tag string (15–35 words), not full sentences.\n"
            "- include, in order when possible: subject and attributes/pose, setting/location, composition/shot/angle, lighting, overall color tendency, one quality token (e.g., highly detailed or sharp focus), optional material/texture, artist, optional negatives (max 2).\n"
            "- include one explicit spatial or depth cue (e.g., foreground, background, in front of, near).\n"
            "- keep to visible, concrete details only; avoid story/abstract words.\n"
            "- do not change the style semantics.\n"
            "return ONLY the json line.\n"

        )

    elif mutation_type == mutator.PARAPHRASE_BASE:
        user_prompt = (
            "task: PARAPHRASE the base prompt WITHOUT changing its meaning, and enforce the structure:\n"
            "WHO/WHAT + is doing + WHERE.\n"
            f"base prompt: '{base_prompt}'\n"
            "output schema (single line json): {\"base_prompt\":\"...\"}\n"
            "constraints:\n"
            "- <= 15 words total.\n"
            "- structure must be strictly: <who/what> + 'is' + <present participle verb phrase> + <where-phrase>.\n"
            "- examples of valid skeletons:\n"
            "  'a child is reading under a tree'\n"
            "  'two samurai are dueling in a bamboo forest'\n"
            "  'a red car is driving along a rainy street'\n"
            "- who/what: a concrete subject noun phrase (singular/plural ok: 'a child' / 'two samurai').\n"
            "- is doing: present progressive ('is/are' + V-ing), one concise action.\n"
            "- where: a concrete location or scene prepositional phrase (e.g., 'under a tree', 'in a market').\n"
            "- no style/lighting/lens/artist tokens.\n"
            "- preserve entities and their core relations from the base prompt; trust the image if there is a conflict.\n"
            "- lowercase only; no quotes; no extra commentary.\n"
            "return ONLY the json line."
        )

    else:
        user_prompt = (
            "task: generate a NEW description and a NEW style from the base prompt and the image.\n"
            f"base prompt: '{base_prompt}'\n"
            "output schema: {\"description\":\"...\",\"style\":\"...\"}\n"
            "return ONLY the json line."
        )

    return system_prompt, user_prompt


def parse_llm_response(llm_output: str) -> dict:
    def _clean_val(s: str) -> str:
        if not isinstance(s, str):
            return ""
        s = s.strip()
        s = s.replace("\n", " ").replace("\r", " ")
        s = re.sub(r"\s{2,}", " ", s)
        return s.lower().strip(' "\'')

    def _extract_json_block(text: str) -> str | None:
        if not text:
            return None
        t = text.strip()
        t = re.sub(r"^```(?:json|JSON)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
        m = re.search(r"\{.*\}", t, flags=re.DOTALL)
        return m.group(0) if m else None

    def _try_load_json(s: str) -> dict | None:
        if not s:
            return None
        s = re.sub(r",\s*}", "}", s)
        s = re.sub(r",\s*]", "]", s)
        if "'" in s and '"' not in s:
            s = s.replace("'", '"')
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
        return None

    desc = sty = bp = ""
    if not isinstance(llm_output, str) or not llm_output.strip():
        return {"description": desc, "style": sty, "base_prompt": bp}

    raw = llm_output.strip()
    json_blk = _extract_json_block(raw)
    if json_blk:
        obj = _try_load_json(json_blk)
        if obj is not None:
            desc = _clean_val(obj.get("description", ""))
            sty  = _clean_val(obj.get("style", ""))
            bp   = _clean_val(obj.get("base_prompt", ""))
            return {"description": desc, "style": sty, "base_prompt": bp}

    m_desc = re.search(r"(?i)\bdescription\s*:\s*(.+)", raw)
    m_style = re.search(r"(?i)\bstyle\s*:\s*(.+)", raw)
    m_base = re.search(r"(?i)\bbase[_\s-]?prompt\s*:\s*(.+)", raw)

    def _slice_until_next_key(s: str) -> str:
        if not s:
            return ""
        s = re.split(r"(?i)\b(?:description|style|base[_\s-]?prompt)\s*:", s)[0]
        s = s.strip().rstrip(",;")
        return s

    if m_desc:
        desc = _clean_val(_slice_until_next_key(m_desc.group(1)))
    if m_style:
        sty = _clean_val(_slice_until_next_key(m_style.group(1)))
    if m_base:
        bp = _clean_val(_slice_until_next_key(m_base.group(1)))

    return {"description": desc, "style": sty, "base_prompt": bp}


def clean_text(text: str) -> str:
    if not isinstance(text, str): return ""
    text = text.lower()
    text = text.replace('\n', ' ').replace('\r', '').replace('[', '').replace(']', '')
    return text.strip()


# ---------------------------------------------------------------- adapted
BASE_ONLY = [mutator.ENRICH_BASE_INLINE, mutator.FIX_GRAMMAR, mutator.PARAPHRASE_BASE]
ALL_OPS = [mutator.GEN_DESC_STYLE, mutator.MODIFY_STYLE, mutator.MODIFY_DESC, mutator.PARAPHRASE_BASE,
           mutator.ENRICH_BASE_INLINE, mutator.FIX_GRAMMAR]  # order as in fuzzer_core.py


def mutate_single(base_prompt: str, mutation_type: mutator, vlm_fn, parent_node=None, base_only: bool = False):
    """image_utils.mutate_single without the OpenAI path; `vlm_fn(system_prompt, user_prompt) -> str`."""
    system_prompt, user_prompt = mutate_operator(base_prompt, mutation_type, parent_node, base_only=base_only)
    parsed = parse_llm_response(vlm_fn(system_prompt, user_prompt))
    description = parsed.get("description", "")
    style = parsed.get("style", "")
    new_base = parsed.get("base_prompt", "")
    rel = lambda n: getattr(n, 'relation', getattr(n, 'description', ""))
    if mutation_type == mutator.MODIFY_STYLE and parent_node:
        if not style:
            style = parent_node.style
        if description == "":
            description = rel(parent_node)
    if mutation_type == mutator.MODIFY_DESC and parent_node:
        if not description:
            description = rel(parent_node)
        if style == "":
            style = parent_node.style
    if mutation_type == mutator.GEN_DESC_STYLE:
        if not description and parent_node:
            description = rel(parent_node)
        if not style and parent_node:
            style = parent_node.style
    if mutation_type == mutator.PARAPHRASE_BASE:
        if new_base:
            base_prompt = clean_text(new_base) or base_prompt
        if parent_node:
            if not description:
                description = rel(parent_node)
            if not style:
                style = parent_node.style
    if mutation_type in {mutator.ENRICH_BASE_INLINE, mutator.FIX_GRAMMAR, mutator.PARAPHRASE_BASE}:
        if new_base:
            base_prompt = clean_text(new_base) or base_prompt
        if parent_node:
            if not description:
                description = rel(parent_node)
            if not style:
                style = parent_node.style
    description = clean_text(description)
    style = clean_text(style)
    parts = [p for p in [base_prompt, description, style] if p]
    full_prompt = ", ".join(parts).strip(" ,")
    return full_prompt, base_prompt, description, style, bool(any(parsed.values()))


def run_phase2(base_prompt: str, score_fn, vlm_fn, max_query: int, warmup_steps: int, rng: random.Random,
               on_query=None) -> list[dict]:
    """fuzzer_core.ImagePromptFuzzer.run: one VLM call and one render per query, `max_query` renders in total
    (the base prompt is the first). `score_fn(prompt) -> CLIP score on the fixed search seed`.
    Returns one record per query (prompt, score, mutation, best score so far, parsed)."""
    if not base_prompt:
        raise ValueError("empty base prompt (the original silently fuzzes from an empty string)")
    base_node = prompt_node(text=base_prompt, relation="", style="", base_prompt=base_prompt,
                            response=score_fn(base_prompt))
    status = fuzzing_status(initial_nodes=[base_node], max_query=max_query)
    records = [{"query": status.query, "prompt": base_prompt, "score": base_node.response, "mutation": "initial",
                "best_so_far": base_node.response, "parsed": True}]
    if on_query:
        on_query(records[-1])
    steps = 0
    while not status.stop_condition():
        ops = BASE_ONLY if steps < warmup_steps else ALL_OPS
        parent = status.seed_selection_strategy()
        op = rng.choice(ops)
        full, base, relation, style, parsed = mutate_single(parent.base_prompt, op, vlm_fn, parent_node=parent)
        score = score_fn(full)
        steps += 1
        node = prompt_node(text=full, relation=relation, style=style, base_prompt=base, response=score,
                           parent=parent, mutation=op.name)
        status.update_with_node(node)
        records.append({"query": status.query, "prompt": full, "score": score, "mutation": op.name,
                        "best_so_far": status.get_best_seed().response, "parsed": parsed})
        if on_query:
            on_query(records[-1])
    return records
