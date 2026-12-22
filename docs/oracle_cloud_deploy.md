# Hosting 24/7 for Free on Oracle Cloud Always Free (Ampere ARM64)

Oracle Cloud Infrastructure (OCI) offers **Always Free** ARM compute (**2 OCPUs, 12 GB RAM, 200 GB block storage** total at \$0/month, no sleep timer). Because **Advanced Production Hybrid RAG Engine** loads PyTorch, Sentence Transformers, ChromaDB, and FlashRank (~1.5–2 GB RAM), this tier runs the entire **Streamlit UI + FastAPI API + ChromaDB + local Ollama** stack cleanly without out-of-memory crashes or Groq API quota limits.

---

## Step 1: Create Your Free Oracle Cloud Account & Stay Under Always Free Limits

1. Sign up at [Oracle Cloud Free Tier](https://www.oracle.com/cloud/free/) (home region recommendation: choose a region with Ampere availability; if free capacity is temporarily full later, see the note in Step 2).
2. Complete identity & card verification (Oracle uses a temporary small verification hold and \$0/month billing on Always Free resources).
3. **Set a \$1 safety budget alert** right away:
   - Go to **Billing & Cost Management > Budgets > Create Budget**, set **Monthly Amount = \$1**, and add an email alert.
   - Do **not** switch instances above `2 OCPUs / 12 GB RAM` or provision more than `200 GB` total boot/block volume storage.

---

## Step 2: Provision the Free Ampere ARM64 VM

In the OCI Console, open **Compute > Instances > Create Instance**:

1. **Name:** `hybrid-rag-arm`
2. **Placement & Image:**
   - **Image:** `Canonical Ubuntu` (24.04 Minimal or 22.04 Minimal, `aarch64` / ARM64)
3. **Shape:** Click **Change Shape** -> **Virtual machine** -> **Ampere** -> **`VM.Standard.A1.Flex`**
   - Set **OCPUs:** `2`
   - Set **Memory (GB):** `12`
   - Confirm the **"Always Free-eligible"** badge is visible.
4. **Networking:** Create or reuse a VCN with a **Public IPv4 address** assigned.
5. **Add SSH Keys:** Download the generated private key (`ssh-key-*.key`) or paste your existing `~/.ssh/id_ed25519.pub`.
6. **Boot Volume:** Leave default (~47–50 GB, well under the 200 GB Always Free allowance).
7. Click **Create**.

> **Tip if `Out of host capacity` appears:** Select a different Availability Domain (`AD-1`, `AD-2`, `AD-3`), try off-peak hours in that region, or upgrade to Pay-As-You-Go while staying strictly inside the **2 OCPUs / 12 GB RAM / 200 GB storage** Always Free quota (still billed \$0/month).

---

## Step 3: Open Ports in Oracle Cloud Security List (VCN Firewall)

OCI drops inbound web traffic at the Virtual Cloud Network level even if Ubuntu UFW allows it:

1. On your Instance details page, click your **Subnet** -> **Security Lists** -> **Default Security List** -> **Add Ingress Rules**.
2. Add rules with **Source CIDR:** `0.0.0.0/0`, **IP Protocol:** `TCP`:
   - **Port `80`** & **`443`** (for automatic HTTPS via Caddy)
   - Optionally **`8501`** (direct Streamlit UI) & **`8000`** (direct FastAPI docs) for testing.

---

## Step 4: One-Command Deployment via SSH

SSH into your new Ubuntu ARM VM:

```bash
chmod 600 ~/Downloads/ssh-key-*.key
ssh -i ~/Downloads/ssh-key-*.key ubuntu@<YOUR_PUBLIC_IP>
```

Run the automated setup script from this repository:

```bash
curl -fsSL https://raw.githubusercontent.com/ShashankS1011/advanced-hybrid-rag/main/deploy/oracle-arm/setup.sh | bash
```

What `setup.sh` does:
1. Installs Docker Engine + Docker Compose plugin.
2. Clones `ShashankS1011/advanced-hybrid-rag` into `~/advanced-hybrid-rag`.
3. Creates `.env` preconfigured for local **Ollama** (`llama3.2`) + `PREWARM_ON_STARTUP=true` (zero Groq key required, or edit `.env` to use Groq).
4. Configures Ubuntu `ufw` firewall rules.
5. Starts `ui` (`:8501`), `api` (`:8000`), `ollama` (`:11434`), and **Caddy** (`:80`/`:443` with automatic Let's Encrypt HTTPS at `https://<YOUR_PUBLIC_IP>.sslip.io`) and pulls `llama3.2`.

---

## Step 5: Verify & Harden

```bash
cd ~/advanced-hybrid-rag
docker compose ps
curl https://<YOUR_PUBLIC_IP>.sslip.io/api/health
```

**Recommended before sharing publicly:**
- Edit `.env` to set `API_AUTH_TOKEN=<strong-random-token>` if you want API write/query endpoints locked behind Bearer auth.
- If using Groq instead of local Ollama, set `LLM_PROVIDER=groq` and `GROQ_API_KEY=...` in `.env`, then run:
  ```bash
  docker compose -f docker-compose.yml -f deploy/oracle-arm/docker-compose.caddy.yml up -d
  ```
