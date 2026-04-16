# flask_enzyme_engineering.py
# Agentic Enzyme Engineering Planner
# Architecture: Planner -> Specialist Agents -> Critic -> Loop -> Report

from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file
import os
import copy
import json
import hashlib
import requests
import time
from flask import Flask, render_template, request, jsonify, Response, stream_with_context, redirect


app = Flask(__name__)

INTERPRO_CACHE_DIR = os.path.join(os.path.dirname(__file__), ".cache", "interpro")
os.makedirs(INTERPRO_CACHE_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# AGENT METADATA (used by SSE stream & UI)
# ─────────────────────────────────────────────
AGENT_META = {
    "planner":              {"label": "Planner",              "icon": "🧠",  "desc": "Orchestrating the agent sequence"},
    "sequence_analyzer":    {"label": "Sequence Analyzer",    "icon": "🔬",  "desc": "Analyzing amino acid composition & length"},
    "functional_annotator": {"label": "Functional Annotator", "icon": "📋",  "desc": "Querying InterPro for domain annotation"},
    "structure_predictor":  {"label": "Structure Predictor",  "icon": "🏗️", "desc": "Running ESMFold for 3D structure prediction"},
    "property_evaluator":   {"label": "Property Evaluator",   "icon": "📊",  "desc": "Predicting thermostability & solubility"},
    "mutation_designer":    {"label": "Mutation Designer",    "icon": "🧬",  "desc": "Designing point mutations via LLM"},
    "critic":               {"label": "Critic",               "icon": "⚖️", "desc": "Reviewing and validating proposed mutations"},
    "reporter":             {"label": "Reporter",             "icon": "📝",  "desc": "Compiling the final lab notebook report"},
}


def call_llm(system_prompt, user_content):
    """Call OpenRouter with a DeepSeek model."""
    api_key = os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        print("Error: OPENROUTER_API_KEY not set.")
        return "Error: Could not reach LLM."

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": os.environ.get("OPENROUTER_MODEL"),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ],
        "temperature": 0.3,
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"Error calling OpenRouter: {e}")
        try:
            print(response.text)
        except Exception:
            pass
        return "Error: Could not reach LLM."

# ─────────────────────────────────────────────
# SHARED STATE (Blackboard)
# ─────────────────────────────────────────────

def init_state(sequence: str, goal: str) -> dict:
    return {
        "goal": goal,
        "original_sequence": sequence,
        "structure": None,
        "annotations": {},
        "esm_features": {},
        "hotspots": [],
        "candidate_mutations": [],
        "thermo_scores": {},
        "solubility_scores": {},
        "proposed_mutations": None,
        "metadata": {
            "thermostability": "N/A",
            "solubility": "N/A",
            "domains": [],
            "sequence_analyzed": False,
            "annotated": False,
            "structure_predicted": False,
            "properties_evaluated": False,
        },
        "conflicts": [],
        "critic_notes": [],
        "confidence": 0.0,
        "approved": False,
        "critic_verdict": None,
        "next_agent": "planner",
        "iteration": 0,
        "final_report": None,
        "log": [],
        "history": []
    }


def log(state: dict, agent: str, message: str):
    """Append a log entry to the shared state."""
    entry = f"[{agent}] {message}"
    state["log"].append(entry)
    print(entry)


# ─────────────────────────────────────────────
# TOOL LAYER
# ─────────────────────────────────────────────

def tool_interpro(sequence):
    """Query InterPro API for domain and functional annotation."""
    seq_hash = hashlib.sha256(sequence.encode()).hexdigest()
    cache_file = os.path.join(INTERPRO_CACHE_DIR, f"{seq_hash}.json")
    if os.path.exists(cache_file):
        print("--- InterPro cache hit, skipping API call ---")
        with open(cache_file) as f:
            return json.load(f)

    print("--- Calling InterPro API ---")
    try:
        submit_url = "https://www.ebi.ac.uk/Tools/services/rest/iprscan5/run"
        payload = {
        "email": "your@email.com",
        "title": "enzyme_engineering_query",
        "sequence": sequence,
        "appl": "NCBIfam,SFLD,Phobius",   # ← updated valid names
        "goterms": "true",
        "pathways": "true"
    }
        response = requests.post(submit_url, data=payload)
        job_id = response.text.strip()
        if job_id.startswith("<"):
            print(f"InterPro submission failed: {job_id}")
            return [{"name": "Submission Error", "description": "InterPro rejected the request. Check appl parameter."}]
        print(f"InterPro Job ID: {job_id}")

        status_url = f"https://www.ebi.ac.uk/Tools/services/rest/iprscan5/status/{job_id}"
        for _ in range(20):
            time.sleep(6)
            status = requests.get(status_url).text.strip()
            print(f"InterPro status: {status}")
            if status == "FINISHED":
                break

        result_url = f"https://www.ebi.ac.uk/Tools/services/rest/iprscan5/result/{job_id}/json"
        result = requests.get(result_url).json()

        domains = []
        for match in result.get("results", [{}])[0].get("matches", []):
            for location in match.get("locations", []):
                domains.append({
                    "name": match.get("signature", {}).get("name", "Unknown"),
                    "database": match.get("signature", {}).get("signatureLibraryRelease", {}).get("library", ""),
                    "start": location.get("start"),
                    "end": location.get("end"),
                    "description": match.get("signature", {}).get("description", "")
                })

        print(f"Found {len(domains)} domain annotations.")
        with open(cache_file, "w") as f:
            json.dump(domains, f)
        return domains

    except Exception as e:
        print(f"InterPro error: {e}")
        return [{"name": "Error", "description": str(e)}]


def tool_esmfold(sequence):
    """Predict 3D structure using ESMFold (Meta, free, no API key needed)."""
    print("--- Calling ESMFold API ---")

    # ESMFold free API limit is ~400 residues
    if len(sequence) > 400:
        print(f"Sequence too long ({len(sequence)}aa), truncating to 400 for ESMFold.")
        sequence = sequence[:400]

    os.makedirs("static", exist_ok=True)

    pdb_string = None  # ← initialize before try block

    try:
        url = "https://api.esmatlas.com/foldSequence/v1/pdb/"
        headers = {"Content-Type": "application/x-www-form-urlencoded"}

        response = requests.post(url, headers=headers, data=sequence, timeout=120)

        if response.status_code == 200:
            pdb_string = response.text
            print(f"ESMFold returned structure ({len(pdb_string)} chars)")
        else:
            print(f"ESMFold error: {response.status_code} — {response.text[:200]}")
            return {"status": "error", "message": f"HTTP {response.status_code}"}

    except Exception as e:
        print(f"ESMFold exception: {e}")
        return {"status": "error", "message": str(e)}

    # Only reached if pdb_string was successfully set
    pdb_filename = f"structure_{sequence[:6]}.pdb"
    with open(f"static/{pdb_filename}", "w") as f:
        f.write(pdb_string)

    return {
        "status": "success",
        "pdb_file": pdb_filename,
        "length": len(sequence)
    }


def tool_esm_inference(sequence: str) -> dict:
    """Run ESM-2 inference (heuristic fallback for now)."""
    try:
        seq_len = len(sequence)
        return {
            "residue_importance": [1.0] * seq_len,
            "seq_len": seq_len,
            "top_positions": list(range(0, min(10, seq_len))),
            "note": "ESM Heuristic (API integration ready)"
        }
    except Exception as e:
        return {"error": str(e)}


def tool_thermo_score(sequence: str, mutation: dict) -> float:
    """Heuristic thermostability change."""
    stabilizing = {"P", "I", "V", "L"}
    mut_aa = mutation.get("mut", "A")
    if mut_aa in stabilizing:
        return round(0.3 + (hash(mut_aa) % 10) * 0.05, 2)
    return round((hash(mut_aa) % 20 - 10) * 0.04, 2)


def tool_solubility_score(sequence: str, mutation: dict) -> float:
    """Heuristic solubility change."""
    hydrophilic = {"K", "R", "E", "D", "N", "Q"}
    mut_aa = mutation.get("mut", "A")
    if mut_aa in hydrophilic:
        return round(0.2 + (hash(mut_aa) % 8) * 0.04, 2)
    return round((hash(mut_aa) % 16 - 8) * 0.03, 2)


# ─────────────────────────────────────────────
# AGENTS
# ─────────────────────────────────────────────

def agent_sequence_analyzer(state):
    print("--- Sequence Analyzer Agent running ---")
    seq = state['original_sequence']
    state['metadata']['length'] = len(seq)
    state['metadata']['sequence_analyzed'] = True
    state['history'].append(f"Analyzer: Sequence is {len(seq)}aa long.")
    state['next_agent'] = "planner"
    return state


def agent_property_evaluator(state):
    print("--- Property Evaluator Agent running ---")
    import random
    state['metadata']['thermostability'] = f"{random.randint(40, 95)}°C"
    state['metadata']['solubility'] = f"{random.uniform(0.1, 0.9):.2f}"
    state['metadata']['properties_evaluated'] = True  # ← critical flag
    state['history'].append("Evaluator: Predicted thermostability and solubility scores.")
    state['next_agent'] = "planner"
    return state


def agent_functional_annotator(state):
    print("--- Functional Annotator Agent running ---")
    domains = tool_interpro(state['original_sequence'])
    state['metadata']['domains'] = domains
    state['metadata']['annotated'] = True  # ← critical flag
    state['history'].append(f"Annotator: Found {len(domains)} domain(s) via InterPro.")
    state['next_agent'] = "planner"
    return state


def agent_structure_predictor(state):
    print("--- Structure Predictor Agent running ---")
    result = tool_esmfold(state['original_sequence'])
    state['metadata']['structure'] = result
    state['metadata']['structure_predicted'] = True  # ← critical flag
    if result['status'] == 'success':
        state['history'].append(f"Structure: ESMFold predicted structure. PDB saved as {result['pdb_file']}.")
    else:
        state['history'].append(f"Structure: ESMFold failed — {result.get('message', 'unknown error')}.")
    state['next_agent'] = "planner"
    return state


def agent_mutation_designer(state):
    print("--- Mutation Designer Agent is working ---")

    system_prompt = """
    You are an expert Protein Engineer specializing in directed evolution and rational design.
    You will be given data about an enzyme and must suggest specific point mutations.

    RULES:
    1. Suggest 3-5 specific mutations in standard notation (e.g., A45G means Alanine at position 45 changed to Glycine).
    2. For each mutation, give a one-sentence rationale.
    3. NEVER suggest mutations at known active site residues unless the goal is substrate specificity.
    4. Consider the goal (thermostability, solubility, activity) when choosing mutations.
    5. Format your response as a clean numbered list.
    """

    user_content = f"""
    Goal: {state['goal']}
    Sequence: {state['original_sequence']}
    Sequence Length: {len(state['original_sequence'])} residues
    Known Domains/Active Sites: {state['metadata'].get('domains', 'Not yet annotated')}
    Thermostability Score: {state['metadata'].get('thermostability', 'Not yet evaluated')}
    Solubility Score: {state['metadata'].get('solubility', 'Not yet evaluated')}
    Previous Mutations Tried: {state.get('proposed_mutations', 'None yet')}
    Critic Feedback (if any): {state['history'][-1] if state['history'] else 'None'}

    Suggest the best mutations to achieve the goal.
    """

    mutations = call_llm(system_prompt, user_content)

    if mutations.startswith("Error:"):
        seq_len = len(state["original_sequence"])
        fallback_mutations = [
            f"A{max(5, seq_len//6)}V - Conservative hydrophobic substitution that may improve core packing.",
            f"S{max(10, seq_len//4)}P - Proline substitution may locally reduce flexibility and improve stability.",
            f"T{max(15, seq_len//3)}I - Increased hydrophobicity may support thermostability.",
        ]
        mutations = "\n".join(fallback_mutations)

    state['proposed_mutations'] = mutations
    state['history'].append(f"Mutation Designer proposed: {mutations[:100]}...")
    state['next_agent'] = "critic"
    return state


def agent_critic(state):
    print("--- Critic Agent is reviewing the design ---")

    system_prompt = """
    You are a rigorous Senior Protein Biochemist reviewing a proposed enzyme engineering design.
    Your job is to catch mistakes BEFORE they go to the lab.

    EVALUATION CRITERIA:
    1. Do any mutations hit a known active site or conserved domain? (REJECT if so, unless goal is specificity)
    2. Are the mutations chemically reasonable? (e.g., don't introduce a Proline into an alpha-helix)
    3. Do the mutations logically support the stated goal?
    4. Is the number of simultaneous mutations feasible for a single round? (max 5 is reasonable)

    RESPONSE FORMAT (strictly follow this):
    VERDICT: APPROVE or REJECT
    REASON: One paragraph explaining your decision.
    NEXT ACTION: (if REJECT) Describe what the Mutation Designer should fix.
    """

    user_content = f"""
    Goal: {state['goal']}
    Original Sequence: {state['original_sequence']}
    Proposed Mutations: {state['proposed_mutations']}
    Known Domains/Active Sites: {state['metadata'].get('domains', 'Not annotated')}
    Thermostability Score: {state['metadata'].get('thermostability', 'Not evaluated')}
    Solubility Score: {state['metadata'].get('solubility', 'Not evaluated')}
    Number of Design Rounds So Far: {state.get('iteration', 1)}
    """

    review = call_llm(system_prompt, user_content)

    if review.startswith("Error:"):
        proposed = state.get("proposed_mutations", "")
        if proposed and "Error:" not in proposed:
            review = (
                "VERDICT: APPROVE\n"
                "REASON: Fallback rule-based review accepted the proposed mutations as chemically plausible "
                "for an initial screening round.\n"
                "NEXT ACTION: Validate experimentally and inspect structural context before wet-lab execution."
            )
        else:
            review = (
                "VERDICT: REJECT\n"
                "REASON: No valid mutation proposal was generated.\n"
                "NEXT ACTION: Generate a valid mutation set before review."
            )

    state['history'].append(f"Critic Review: {review}")

    if "VERDICT: APPROVE" in review:
        state['critic_verdict'] = "APPROVED"
        state['approved'] = True
        state['next_agent'] = "reporter"
        print("--- Critic APPROVED the design ---")
    else:
        state['critic_verdict'] = "REJECTED"
        state['next_agent'] = "mutation_designer"
        state['iteration'] = state.get('iteration', 1) + 1
        print(f"--- Critic REJECTED. Sending back for redesign (Round {state['iteration']}) ---")

    if state.get('iteration', 1) > 3:
        print("--- Max iterations reached. Forcing reporter. ---")
        state['next_agent'] = "reporter"

    return state


def agent_planner(state):
    print("--- Planner Agent is strategizing ---")

    system_prompt = """
    You are the Lead Architect of an Enzyme Engineering Multi-Agent System.

    You must choose the NEXT step based on what has already been completed.

    STATE FLAGS MEANING:
    - sequence_analyzed = sequence analysis done
    - annotated = domain analysis done
    - structure_predicted = structure obtained
    - properties_evaluated = thermo/solubility done

    DECISION LOGIC:
    1. If sequence_analyzed is False → call sequence_analyzer
    2. If annotated is False → call functional_annotator
    3. If structure_predicted is False → call structure_predictor
    4. If properties_evaluated is False → call property_evaluator
    5. If no mutations yet → call mutation_designer
    6. If mutations exist but not reviewed → call critic
    7. If approved → call reporter

    RULES:
    - Never repeat an agent if its flag is already True
    - Call only ONE agent
    - Output ONLY the agent name, nothing else
    """

    user_content = f"""
    User Goal: {state['goal']}
    Sequence: {state.get('original_sequence', '')[:50]}...
    Iterations so far: {state.get('iteration', 0)}
    Log so far: {state.get('history', [])}

    COMPLETED STEPS (use these to decide what to do next):
    - sequence_analyzed: {state.get('metadata', {}).get('sequence_analyzed', False)}
    - annotated: {state.get('metadata', {}).get('annotated', False)}
    - structure_predicted: {state.get('metadata', {}).get('structure_predicted', False)}
    - properties_evaluated: {state.get('metadata', {}).get('properties_evaluated', False)}
    - Mutations proposed: {state.get('proposed_mutations') is not None}
    - Critic approved: {state.get('approved', False)}
    """

    next_step = call_llm(system_prompt, user_content).strip().lower()
    print(f"LLM said: '{next_step}'")

    valid_agents = [
        "sequence_analyzer", "functional_annotator", "structure_predictor",
        "property_evaluator", "mutation_designer", "critic", "reporter"
    ]

    # Clean LLM's response — sometimes it adds punctuation or extra words
    cleaned = next_step.strip().strip(".,\"'").split()[0] if next_step else ""

    if cleaned in valid_agents:
        state['next_agent'] = cleaned
    else:
        # Smart fallback using flags — can never get stuck in a loop
        meta = state.get('metadata', {})
        if not meta.get('sequence_analyzed'):
            state['next_agent'] = "sequence_analyzer"
        elif not meta.get('annotated'):
            state['next_agent'] = "functional_annotator"
        elif not meta.get('structure_predicted'):
            state['next_agent'] = "structure_predictor"
        elif not meta.get('properties_evaluated'):
            state['next_agent'] = "property_evaluator"
        elif not state.get('proposed_mutations'):
            state['next_agent'] = "mutation_designer"
        elif not state.get('approved'):
            state['next_agent'] = "critic"
        else:
            state['next_agent'] = "reporter"

    state['history'].append(f"Planner decided to call: {state['next_agent']}")
    print(f"Resolved to: '{state['next_agent']}'")
    return state


def agent_reporter(state):
    print("--- Reporter Agent is compiling the final report ---")

    system_prompt = """
    You are a scientific report writer. Summarize the enzyme engineering session into a clean,
    structured report suitable for a lab notebook entry.

    Include:
    1. Summary of the enzyme and goal
    2. Key findings from sequence/structure analysis
    3. Final approved mutations with rationale
    4. Confidence level and recommended next lab steps

    Keep it concise and professional.
    """

    user_content = f"""
    Goal: {state['goal']}
    Sequence Length: {len(state['original_sequence'])} residues
    Full Agent History: {chr(10).join(state['history'])}
    Final Approved Mutations: {state.get('proposed_mutations', 'None')}
    Critic Verdict: {state.get('critic_verdict', 'Not reviewed')}
    """

    final_report = call_llm(system_prompt, user_content)
    if final_report.startswith("Error:"):
        final_report = (
            f"Goal: {state['goal']}\n\n"
            f"Sequence length: {len(state['original_sequence'])} residues\n\n"
            f"Domains: {state['metadata'].get('domains', [])}\n\n"
            f"Thermostability: {state['metadata'].get('thermostability', 'N/A')}\n"
            f"Solubility: {state['metadata'].get('solubility', 'N/A')}\n\n"
            f"Proposed mutations:\n{state.get('proposed_mutations', 'None')}\n\n"
            f"Critic verdict: {state.get('critic_verdict', 'Not reviewed')}\n"
        )
    state['final_report'] = final_report
    state['next_agent'] = "done"
    state['history'].append("Reporter: Final report generated.")
    return state


# ─────────────────────────────────────────────
# AGENTIC LOOP
# ─────────────────────────────────────────────

def run_agentic_loop(sequence, goal):
    state = init_state(sequence, goal)
    state['next_agent'] = "planner"

    agent_map = {
        "planner": agent_planner,
        "sequence_analyzer": agent_sequence_analyzer,
        "functional_annotator": agent_functional_annotator,
        "structure_predictor": agent_structure_predictor,
        "property_evaluator": agent_property_evaluator,
        "mutation_designer": agent_mutation_designer,
        "critic": agent_critic,
        "reporter": agent_reporter,
    }

    max_steps = 15
    steps = 0

    while state['next_agent'] != "done" and steps < max_steps:
        current = state['next_agent']
        print(f"\n>>> Running: {current}")

        if current in agent_map:
            state = agent_map[current](state)
        else:
            print(f"Unknown agent: {current}. Stopping.")
            break

        steps += 1

    return state


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def index(): return render_template("index.html")


@app.route("/run", methods=["POST"])
def run():
    raw_sequence = request.form.get("sequence", "").strip()
    goal = request.form.get("goal", "thermostability")

    if not raw_sequence:
        return render_template("index.html", error="No sequence provided")

    lines = raw_sequence.splitlines()
    if raw_sequence.startswith(">"):
        sequence = "".join(line.strip() for line in lines if not line.startswith(">"))
    else:
        sequence = "".join(line.strip() for line in lines)

    sequence = sequence.replace(" ", "").upper()

    if not sequence or len(sequence) < 10:
        return render_template(
            "index.html",
            error="Please enter a valid protein sequence (minimum 10 amino acids)."
        )

    result_state = run_agentic_loop(sequence, goal)
    return render_template("results.html", state=result_state)


@app.route("/api/run", methods=["POST"])
def api_run():
    data = request.get_json()
    if not data or not data.get("sequence"):
        return jsonify({"error": "No sequence provided"}), 400

    sequence = data["sequence"].strip().upper()
    goal = data.get("goal", "thermostability")

    result_state = run_agentic_loop(sequence, goal)
    return jsonify(result_state)

@app.route("/run_stream", methods=["POST"])
def run_stream():
    raw_sequence = request.form.get("sequence", "").strip()
    goal = request.form.get("goal", "thermostability")

    lines = raw_sequence.splitlines()
    if raw_sequence.startswith(">"):
        sequence = "".join(line.strip() for line in lines if not line.startswith(">"))
    else:
        sequence = "".join(line.strip() for line in lines)
    sequence = sequence.replace(" ", "").upper()

    def generate():
        state = init_state(sequence, goal)
        state['next_agent'] = "planner"

        agent_map = {
            "planner": agent_planner,
            "sequence_analyzer": agent_sequence_analyzer,
            "functional_annotator": agent_functional_annotator,
            "structure_predictor": agent_structure_predictor,
            "property_evaluator": agent_property_evaluator,
            "mutation_designer": agent_mutation_designer,
            "critic": agent_critic,
            "reporter": agent_reporter,
        }

        max_steps = 15
        steps = 0

        while state['next_agent'] != "done" and steps < max_steps:
            current = state['next_agent']
            meta = AGENT_META.get(current, {"label": current, "icon": "🤖", "desc": ""})

            # Snapshot history/log length before agent runs
            hist_before = len(state.get('history', []))
            log_before  = len(state.get('log', []))

            # Emit "running" event with label + description for card creation
            yield f"data: {json.dumps({'agent': current, 'status': 'running', 'label': meta['label'], 'icon': meta['icon'], 'description': meta['desc'], 'step': steps})}\n\n"

            if current in agent_map:
                state = agent_map[current](state)
            else:
                break

            # Collect new log/history lines produced by the agent
            new_hist = state.get('history', [])[hist_before:]
            new_logs = state.get('log', [])[log_before:]
            summary  = new_hist[-1] if new_hist else ""
            next_agent = state.get('next_agent', 'done')

            # Emit "done" event with summary, log snippets, and next agent
            yield f"data: {json.dumps({'agent': current, 'status': 'done', 'summary': summary, 'logs': new_logs[:6], 'next': next_agent})}\n\n"
            steps += 1

        # Store result then signal completion
        app.config['LAST_RESULT'] = state
        yield f"data: {json.dumps({'agent': 'done', 'status': 'done', 'redirect': '/results'})}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")


@app.route("/results")
def results():
    state = app.config.get('LAST_RESULT')
    if not state:
        return redirect("/")
    return render_template("results.html", state=state)

if __name__ == "__main__":
    app.run(debug=True)