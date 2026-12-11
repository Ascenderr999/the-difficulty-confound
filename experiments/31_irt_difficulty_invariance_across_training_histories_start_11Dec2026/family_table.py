"""Write the WILD family table from the 65 model names alone (no scores). Used for PROTOCOL.md Step 0 and by e3_wild.py."""
import re, json, sys
FAM = {"01-ai":"Yi (01.AI)","CohereForAI":"Cohere","Qwen":"Qwen (Alibaba)","allenai":"AI2 OLMo","claude":"Anthropic Claude","deepseek-ai":"DeepSeek",
 "gpt":"OpenAI GPT","ibm-granite":"IBM Granite","llama":"Meta Llama","microsoft":"Microsoft Phi","mistralai":"Mistral AI","nova":"Amazon Nova",
 "nvidia":"NVIDIA","swiss-ai":"Swiss AI Apertus","tiiuae":"TII Falcon","utter-project":"EuroLLM","zai-org":"Zhipu GLM"}
def family(m):
    k = m.split("/")[0] if "/" in m else re.split(r"[-_]", m)[0]
    return FAM[k]
def lineage(m):
    n = m.split("/")[-1]
    # merge Math/Coder fine-tunes of a base generation and size into that base lineage when same generation+size (rule fixed from names)
    n2 = re.sub(r"-(Math|Coder)-", "-", n)
    if n2.startswith("Qwen2.5-14B") or n2.startswith("Yi-9B"): n2 = n  # no base of that size in the list: own lineage
    n2 = re.sub(r"-(Instruct|Chat|instruct|chat)(-hf)?$", "", n2)
    n2 = re.sub(r"-(Instruct|Chat)-", "-", n2)
    return family(m) + " :: " + n2
def rows():
    ms = [l.strip() for l in open(sys.argv[1] if len(sys.argv) > 1 else "models.txt") if l.strip()]
    out = []
    for m in ms:
        out.append({"model": m, "family": family(m), "lineage": lineage(m)})
    from collections import Counter
    cf = Counter(r["family"] for r in out)
    for r in out:
        r["family_size"] = cf[r["family"]]
        r["eligible_G7"] = cf[r["family"]] >= 6
    cl = Counter(r["lineage"] for r in out)
    for r in out: r["lineage_size"] = cl[r["lineage"]]
    return out
if __name__ == "__main__":
    R = rows()
    print("| model | developer family | lineage | family size | G7-eligible (family has at least 6 models) |\n|---|---|---|---|---|")
    for r in R: print(f"| {r['model']} | {r['family']} | {r['lineage']} | {r['family_size']} | {'yes' if r['eligible_G7'] else 'no'} |")
    json.dump(R, open("family_table.json", "w"), indent=1)
