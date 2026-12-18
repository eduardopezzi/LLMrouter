# LLMrouter

LLMrouter is an OpenAI-compatible gateway for chat and Ollama embedding requests. It routes chat requests across a configured model catalog and records observations for self-evaluation.

## Documentação

O [índice de documentação](docs/README.md) organiza guias e pesquisas,
documentos técnicos de desenvolvimento e recursos já implementados.
O [roadmap único](docs/ROADMAP.md) reúne a evolução do gateway, a otimização
de tokens (E1–E7) e o streaming replay (E2.5).

## Docker

Build:

```bash
docker build -t llmrouter .
```

Run with API authentication:

```bash
docker run --rm -p 12345:12345 \
  -e LLMROUTER_SERVER__API_KEY="your-secret-key" \
  -e LLMROUTER_PROVIDERS__OLLAMA__BASE_URL="http://host.docker.internal:11434" \
  -e LLMROUTER_EVALUATOR__OLLAMA__BASE_URL="http://host.docker.internal:11434" \
  llmrouter
```

Use:

```bash
curl -H "Authorization: Bearer your-secret-key" http://localhost:12345/v1/models
```

## Atualizar os modelos utilizados

O catálogo carregado pelo LLMrouter fica em `config/models.yaml` (ou no caminho
definido por `LLMROUTER_MODELS_FILE`). Para adicionar, remover ou atualizar um
modelo, edite a lista `models` desse arquivo. Exemplo:

`config/models.yaml` é uma configuração local ignorada pelo Git. O exemplo
versionado fica em `config/models.example.yaml`; atualize-o quando quiser mudar
os padrões compartilhados do projeto.

```yaml
models:
  - name: "ollama/exemplo:latest"
    provider: "ollama"
    api_base: "http://localhost:11434"
    roles: ["review", "fix"]
    priority: 1
    rollout_percentage: 100
    description: "Modelo usado para revisão e correções."
    max_tokens: 32768
    context_window: 131072
    prompt_cost_per_1m_tokens: 0
    completion_cost_per_1m_tokens: 0
    benchmark_scores:
      MMLU-Pro: 84.2
      LiveCodeBench: 71.5
      Codeforces: 2816
```

Os campos `name` e `provider` são obrigatórios. `roles` define para quais tarefas
o modelo pode ser selecionado, `priority` desempata modelos equivalentes (menor
número tem preferência) e `rollout_percentage` controla quanto tráfego ele pode
receber (`0` desativa e `100` libera totalmente). Use em `provider` um provedor
suportado pelo projeto e configure sua credencial correspondente no `.env`.

Em **Models**, selecione um modelo e pressione `t` para escolher seu modo
de raciocínio. Pressione `s` para salvar e reinicie o servidor para aplicar.
O catálogo declara as opções verificadas em `reasoning_modes` e guarda a
escolha em `reasoning_mode`. A opção **Padrão** retoma o comportamento padrão
da integração. Uma configuração explícita na requisição tem precedência.

- Z.ai GLM-5.3 e GLM-5.3-Flash aceitam `low`, `high` e `max`. GLM-5-Turbo aceita ligar ou desligar o raciocínio. [GLM-5.3](https://docs.z.ai/guides/llm/glm-5.3) · [Flash](https://docs.z.ai/guides/vlm/glm-5.3-flash) · [Turbo](https://docs.z.ai/guides/llm/glm-5-turbo)
- DeepSeek Flash e V4 Pro aceitam `off`, `low`, `high` e `max`. [DeepSeek Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/)
- Ollama usa os valores da tag retornados por `/api/show`. O catálogo traduz os controles booleanos para `on` e `off`. Tags sem valores confirmados ficam sem opções no menu. [Ollama Thinking](https://docs.ollama.com/capabilities/thinking) · [API compatível com OpenAI](https://docs.ollama.com/api/openai-compatibility)

`tier` indica a capacidade do modelo. A lista opcional `routing_tiers` define os
tiers de pedido em que ele concorre na seleção inicial de `auto`. Por exemplo,
com `tier: 1` e `routing_tiers: [1, 2]`, o modelo concorre diretamente em T1 e T2.
A expansão por especialista ou família respeita a lista explícita. Sem a lista,
o roteador usa o próprio `tier` na seleção inicial. O fallback entre tiers
continua disponível quando faltam candidatos elegíveis.

`benchmark_scores` é opcional e recebe as medições reais publicadas para o
modelo. Percentuais podem ser informados em `0–100` ou `0–1`; o rating de
`Codeforces` pode permanecer na escala Elo original. Não preencha notas
estimadas: sem dados para um modelo ou benchmark, o router usa tier, custo,
prioridade e saúde como fallback.

### Atualização periódica dos benchmarks

As notas coletadas ficam separadas do catálogo de modelos em
`data/model_benchmarks.yaml`. Cada valor traz fonte, data de coleta e
metodologia; as URLs, tabelas e colunas aceitas ficam em
`data/benchmark_sources.yaml`. Cadastre somente fontes oficiais/model cards e
nunca faça scraping genérico de páginas de terceiros.

Cada modelo expõe também `benchmark_sources`, uma lista de URLs HTTPS de
referência. Ela pode ser declarada manualmente no `config/models.yaml` e é
complementada automaticamente, em memória, pelas URLs cujas tabelas passaram
na atualização do catálogo. Esses links facilitam novas pesquisas e auditoria,
mas não influenciam o roteamento sem uma nota validada.

```bash
make benchmarks-refresh # baixa, valida e atualiza o catálogo local
make benchmarks-check   # verifica se há mudança sem gravar arquivos
make benchmarks-research # pesquisa na web e gera propostas para revisão humana
llmrouter catalog-sync # inventaria modelos locais do Ollama e gera propostas
make providers-sync # verifica docs/modelos oficiais e recalcula prioridades
make providers-update # adiciona/retira modelos do catálogo ativo
llmrouter panel --benchmark-leaderboard # mostra os 3 melhores por benchmark
llmrouter tui # abre a interface interativa em tela cheia
```

O `llmrouter tui` usa uma interface em abas inspirada no `precog-tui`: `1`–`4`
alternam Overview, Routing, Models e Usage. Na aba `Models`, as setas
selecionam o modelo; `q`/`k` sobem, `a`/`j` descem, `e` alterna
`enabled`/`disabled`, `s` salva e `r` recarrega. `Ctrl+Q` sai e `?` mostra a
ajuda.

O painel informa a cobertura total e quantos modelos participaram de cada
benchmark. Quando existe apenas um candidato, o resultado aparece como
`insufficient coverage`, pois não representa uma comparação. Benchmarks com
métricas ou versões diferentes permanecem separados para evitar rankings
enganosos.

Com `LLMROUTER_BENCHMARKS__REFRESH_ENABLED=true` (padrão), o próprio processo
do LLMrouter executa a primeira verificação em background ao iniciar e repete a
cada 360 horas (15 dias). Uma fonte que não valide a tabela declarada falha sem
alterar o catálogo anterior. Quando há mudança, o router recarrega as notas em
memória, sem reinício. Para persistir atualizações em Docker, monte `data/`
como volume.

No mesmo ciclo, o LLMrouter seleciona um modelo do catálogo ativo, com fallback
entre provedores e timeout por tentativa, para avaliar os extratos das fontes
e gravar sugestões em
`data/benchmark_research_proposals.json`. Para cada modelo configurado que ainda
não tenha notas, o LLMrouter também faz uma busca
web de descoberta e entrega os resultados ao LLM para avaliação. Um alias cloud
é convertido em um nome pesquisável: por exemplo,
`ollama/deepseek-v4-pro:cloud` gera a consulta `deepseek v4 pro benchmark
results`. A busca e o LLM apenas criam propostas; eles não podem atribuir notas
nem aprovar equivalência entre variantes. Agregadores como LangDB servem para
descoberta, enquanto a promoção exige uma fonte oficial, identidade exata do
modelo e revisão humana. O arquivo de propostas é gerado localmente e ignorado
pelo Git.

Controle essa descoberta com
`LLMROUTER_BENCHMARKS__RESEARCH_INTERNET_SEARCH_ENABLED` e limite os resultados
por modelo com `LLMROUTER_BENCHMARKS__RESEARCH_INTERNET_SEARCH_MAX_RESULTS`
(padrão: 5). Essas sugestões **nunca** alteram automaticamente as fontes, notas
ou catálogo.

O avaliador de qualidade também pode usar a seleção e o fallback do roteador
com `LLMROUTER_EVALUATOR__USE_ROUTER=true`. Nesse modo, prompts e respostas
são submetidos à redação de dados sensíveis antes do envio ao provedor.

### Verificação semanal dos provedores

O workflow `.github/workflows/weekly-provider-catalog.yml` roda toda segunda-feira
e consulta as fontes oficiais listadas em `data/provider_sources.yaml`. Ele registra
hashes das páginas, inventaria modelos disponíveis quando a API do provedor permite,
gera propostas para modelos novos/retirados e recalcula as prioridades usando os
benchmarks locais. O workflow abre um Pull Request para revisão; nenhum modelo novo
é ativado automaticamente. Para consultar as APIs diretas, configure os secrets
`OLLAMA_API_KEY` e `DEEPSEEK_API_KEY` quando aplicável.

No painel interativo, abra `Models > Update model catalog` para reconciliar o
catálogo ativo com as fontes oficiais. `providers-update` faz a mesma operação
pela linha de comando. Modelos encontrados são adicionados com configuração
conservadora; modelos ausentes são desativados (`enabled: false`) após duas
consultas completas bem-sucedidas. Uma falha de rede limpa a sequência de
ausências daquele provedor. Se um modelo voltar a aparecer, ele é reativado.
Modelos excluídos por `model_allowlist` ou `model_denylist` são desativados na
sincronização, mesmo que continuem aparecendo na fonte do provedor.
Entradas desativadas e comentários permanecem no YAML para preservar o histórico.
Novos modelos recebem limites e papéis genéricos; revise preço, contexto e papéis
do provedor antes de depender deles em produção. Eles entram com
`rollout_percentage: 0`, então o roteamento automático não os seleciona até você
promovê-los. No painel, use `Routing > Rollout %` para iniciar um canary (por
exemplo, 5%) e aumentar o percentual depois de validar o modelo.
Mantenha `LLMROUTER_ROLLOUT__ENABLED=true` no servidor: com essa opção em
`false`, o filtro inteiro é ignorado, inclusive para modelos com rollout `0`.

No painel interativo, em `Models > Promote model`, a lista de prioridade mostra
todo o catálogo, inclusive entradas com `enabled: false`. Escolha `Reorder`
para editar com `↑`/`↓` (ou `j`/`k`); pressione `e` para alternar o status do
modelo selecionado, `Enter` para salvar e `q` para cancelar. Pela linha de
comando, o mesmo status pode ser alterado diretamente no `config/models.yaml`:

```yaml
- name: ollama/glm-5.3-flash:cloud
  enabled: true
```

Para modelos Ollama locais, disponibilize o modelo antes de reiniciar:

```bash
ollama pull exemplo:latest
```

`llmrouter catalog-sync` consulta somente `/api/tags` do Ollama e grava
`data/model_catalog_proposals.json`. Ele sugere a inclusão de modelos locais
descobertos com rollout inicial `0` e pede verificação para modelos locais
configurados que não aparecem mais. Modelos Cloud não são tratados como locais;
o comando nunca altera `config/models.yaml`.

Valide o YAML e o catálogo sem iniciar o servidor:

```bash
PYTHONPATH=src python -c \
  'from llmrouter.core.registry import load_model_registry; print([m.name for m in load_model_registry("config/models.yaml").all()])'
```

Depois da edição, reinicie o LLMrouter, pois alterações manuais no YAML não são
recarregadas automaticamente:

```bash
# execução local: encerre o processo atual e rode novamente
llmrouter

# serviço systemd
sudo systemctl restart llmrouter
```

Se estiver usando Docker sem montar `config/models.yaml` como volume, reconstrua
a imagem antes de recriar o container. Por fim, confirme o catálogo carregado:

```bash
curl -H "Authorization: Bearer $LLMROUTER_SERVER__API_KEY" \
  http://localhost:12345/v1/models
```

Mantenha também `config/models.example.yaml` atualizado quando a alteração deve
virar o padrão do projeto. Se `config/models.yaml` não existir, o LLMrouter cria
esse arquivo copiando o catálogo de exemplo; ele não sobrescreve um catálogo
ativo já existente.

## Integração com PRecog

O LLMrouter pode ser usado pelo PRecog como backend OpenAI-compatible. Neste
modo, o PRecog mantém RAG, memória, pgvector, análise de testes e contexto; o
LLMrouter fica responsável por escolher o modelo/provedor e aplicar fallback.

Endpoint principal:

```text
POST http://localhost:12345/v1/chat/completions
```

Exemplo:

```bash
curl -X POST http://localhost:12345/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secret-key" \
  -d '{
    "task_role": "review",
    "messages": [
      {"role": "system", "content": "You are a senior code reviewer."},
      {"role": "user", "content": "Review this diff..."}
    ],
    "temperature": 0.1
  }'
```

`task_role` é opcional, mas recomendado para chamadas vindas do PRecog. Valores
úteis hoje incluem `review`, `test_generation`, `fix`, `summarization`,
`documentation`, `refactoring`, `security_audit`, `architecture` e `migration`.
Também é possível enviar o papel em `llmrouter.task_role` ou `extra.task_role`.

## Embeddings OpenAI-compatible

O endpoint `POST /v1/embeddings` adapta pedidos OpenAI-compatible à API nativa
de embeddings do Ollama (`/api/embed`). Use `auto` para o modelo definido em
`semantic.model_name`, `ollama/<modelo>` ou apenas o nome do modelo. O modelo
precisa estar disponível no Ollama e o
provedor Ollama precisa estar habilitado no catálogo/configuração.

```bash
curl -X POST http://localhost:12345/v1/embeddings \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $LLMROUTER_SERVER__API_KEY" \
  -d '{"model":"ollama/embeddinggemma:latest","input":"texto para vetorizar"}'
```

Para cadastrar o LLMrouter como provedor de embeddings no RAGFlow, use a URL
base `http://host.docker.internal:12345/v1` quando ambos estiverem no Yoda,
informe o nome do modelo de embedding do Ollama e use a API key do LLMrouter.

### Diretivas no prompt

Para clientes como o Cline, onde nem sempre é prático enviar metadados JSON, o
LLMrouter também aceita diretivas curtas no começo do prompt. Elas devem aparecer
nas primeiras 5 linhas de uma mensagem:

```text
{{project:PRecog}} {{task:deep_research}}

Investigue como melhorar o pipeline de memória/RAG.
```

Aliases aceitos:

| Diretiva | Aliases | Uso |
| -------- | ------- | --- |
| `project` | `p` | Namespace de memória/RAG do projeto |
| `task` | `t`, `task_role`, `role` | Papel da tarefa para roteamento |
| `model` | `m`, `preferred_model` | Modelo preferido quando `model=auto` |

As diretivas `project`/`p` e `model`/`m` são tolerantes a erro de grafia. O
LLMrouter usa `difflib.get_close_matches(..., cutoff=0.0)` para aproximar o
valor digitado ao modelo mais próximo do catálogo e ao projeto/repositório mais
próximo encontrado localmente. Valores exatos continuam tendo prioridade.

Exemplos:

```text
{{p:LLMrouter}} {{t:review}} {{m:ollama/kimi-k2.7-code:cloud}}
Revise a mudança antes do deploy.
```

```text
{{project:PRecog}} {{task:refactoring}}
Refatore este módulo mantendo compatibilidade com a API atual.
```

Metadados explícitos no payload têm prioridade sobre as diretivas do prompt. Ou
seja, `llmrouter.project`, `task_role` e `model` enviados em JSON vencem o texto
quando ambos existirem. O parser só lê as primeiras linhas de cada mensagem para
evitar conflito com código, Markdown, templates e diffs.

### Publicação de observações no PRecog

O LLMrouter também pode enviar observações e feedback para os endpoints internos
do PRecog. Habilite no `.env`:

```env
LLMROUTER_PRECOG__ENABLED=true
LLMROUTER_PRECOG__BASE_URL=http://localhost:8888
LLMROUTER_PRECOG__API_KEY=mesmo-token-configurado-no-precog
LLMROUTER_PRECOG__PROJECT=llmrouter
```

`LLMROUTER_PRECOG__API_KEY` deve ter o mesmo valor de
`PRECOG_INTERNAL_API_KEY` no PRecog. Por compatibilidade, o LLMrouter também
aceita diretamente `PRECOG_INTERNAL_API_KEY` e
`LLMROUTER_OBSERVATION_API_KEY`; a configuração
`LLMROUTER_PRECOG__API_KEY` tem prioridade quando mais de uma estiver definida.

Após cada chamada, o LLMrouter envia em modo best-effort:

```text
POST /internal/llmrouter/observations
```

A resposta OpenAI-compatible inclui `llmrouter.request_id`. Para chamadas
streaming, o mesmo valor é exposto no header `X-LLMrouter-Request-Id`.

Para registrar feedback posterior:

```bash
curl -X POST http://localhost:12345/v1/llmrouter/feedback \
  -H "Authorization: Bearer your-secret-key" \
  -H "Content-Type: application/json" \
  -d '{
    "request_id": "llmrouter-request-id",
    "outcome": {
      "accepted": true,
      "tests_passed": true,
      "validated": true,
      "rating": 5
    }
  }'
```

Esse endpoint encaminha para:

```text
PATCH /internal/llmrouter/observations/{request_id}
```

Para descobrir os papéis disponíveis no catálogo carregado:

```bash
curl http://localhost:12345/health
```

### Inspecionar roteamento semântico

Quando `LLMROUTER_SEMANTIC__ENABLED=true`, o runtime usa o `HybridScorer`
para combinar heurísticas e embeddings. Para calibrar a classificação sem chamar
provedores externos:

Antes da afinidade semântica, o router classifica a complexidade e o tipo de
demanda. Prompts simples permanecem em T1, demandas moderadas usam T2 e tarefas
complexas usam T3. Se a demanda inferida não tiver especialista no tier escolhido,
um modelo de outro tier com a role adequada é incluído e priorizado.

| Complexidade | Exemplos | Tier preferencial |
| --- | --- | --- |
| Simples | resumo curto, documentação pequena, pergunta direta | T1 / modelo leve |
| Moderada | correção, review, testes, refatoração ou migração pontual | T2 |
| Complexa | segurança, várias ações, código/contexto extenso | T3 / modelo forte |

Os limiares e o redirecionamento por intenção são configuráveis:

```env
LLMROUTER_ROUTING__INTENT_ROUTING=true
LLMROUTER_ROUTING__SIMPLE_PROMPT_THRESHOLD=0.33
LLMROUTER_ROUTING__COMPLEX_PROMPT_THRESHOLD=0.66
```

Além da role, o scorer compara o prompt com a base
`benchmark_knowledge_base.py`. As afinidades acima do limiar são normalizadas
para somar `1.0` e usadas como pesos sobre `benchmark_scores` dos modelos. Isso
permite que um prompt misto distribua peso entre, por exemplo, contexto longo,
engenharia de software e terminal. O ranking dinâmico só é aplicado quando há
notas compatíveis; caso contrário, o comportamento anterior é preservado.

```env
LLMROUTER_SEMANTIC__ENABLED=true
LLMROUTER_SEMANTIC__BACKEND=ollama
LLMROUTER_SEMANTIC__MODEL_NAME=embeddinggemma:latest
LLMROUTER_SEMANTIC__OLLAMA_BASE_URL=http://localhost:11434
LLMROUTER_SEMANTIC__BENCHMARK_KNOWLEDGE_BASE_PATH=benchmark_knowledge_base.py
LLMROUTER_SEMANTIC__BENCHMARK_SIMILARITY_THRESHOLD=0.30
LLMROUTER_SEMANTIC__BENCHMARK_TOP_K=5
LLMROUTER_ROUTING__DYNAMIC_BENCHMARK_ROUTING=true
```

Por padrão, os embeddings são gerados localmente pela API do Ollama usando
`embeddinggemma:latest`; o mesmo vetor é usado para os papéis e para a base de
benchmarks. Caso necessário, habilite o fallback opcional do SentenceTransformers
com `LLMROUTER_SEMANTIC__FALLBACK_TO_SENTENCE_TRANSFORMERS=true` e instale
`pip install -e '.[ml]'`.

```bash
curl -X POST http://localhost:12345/v1/llmrouter/semantic/inspect \
  -H "Authorization: Bearer your-secret-key" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Review this architecture and identify security risks."}'
```

Via CLI:

```bash
llmrouter semantic-inspect "Review this architecture and identify security risks." --json
```

O resultado inclui `complexity_level`, `task_type`, score, tier, afinidades de
benchmark e a decomposição completa dos sinais usados na decisão.

## Integração com o Cline

O [Cline](https://github.com/cline/cline) é um agent de coding autônomo para VS Code.
Como o LLMrouter implementa a API OpenAI (`/v1/chat/completions`, `/v1/models`)
com **streaming SSE** e **function calling** (tool calls), basta usar o provider
**OpenAI Compatible** do Cline.

### Pré-requisitos

1. **LLMrouter rodando** na porta `12345` (ver [Local Server](#local-server)).
2. **Ollama** rodando em `http://localhost:11434` com os modelos do catálogo
   local (`config/models.yaml`). Se ele não existir, o LLMrouter cria uma cópia
   a partir de `config/models.example.yaml`.
3. **API Key** configurada no LLMrouter via `LLMROUTER_SERVER__API_KEY` no `.env`.

### Configuração no Cline (VS Code)

1. Abra o Cline: `Cmd/Ctrl + Shift + P` → `Cline: Focus on View`
2. Clique no ícone de **Configurações** (⚙️)
3. Em **API Provider**, selecione: **OpenAI Compatible**
4. Preencha:

   | Campo        | Valor                                      |
   | ------------ | ------------------------------------------ |
   | **Base URL** | `http://localhost:12345/v1`                |
   | **API Key**  | Valor de `LLMROUTER_SERVER__API_KEY`       |
   | **Model**    | `auto` (roteamento) ou modelo do catálogo  |

5. Clique em **Let's go!**

> **Dica:** `auto` ativa o roteamento inteligente. Para respostas instantâneas em
> testes rápidos, use um modelo local: `ollama/qwen2.5-coder:3b`.

### Modelos recomendados para o Cline

| Uso                | Model                          | Tipo   |
| ------------------ | ------------------------------ | ------ |
| Roteamento auto    | `auto`                         | Auto   |
| Rápido / local     | `ollama/qwen2.5-coder:3b`      | Local  |
| Coding pesado      | `ollama/qwen3-coder:480b-cloud`| Cloud  |
| Code review / fix  | `ollama/kimi-k2.7-code:cloud`  | Cloud  |
| Arquitetura        | `ollama/deepseek-v4-pro:cloud` | Cloud  |

### Validação rápida

```bash
# Streaming (como o Cline usa)
curl -N -X POST http://localhost:12345/v1/chat/completions \
  -H "Authorization: Bearer $LLMROUTER_SERVER__API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Olá!"}],"stream":true}'
```

Guia completo com troubleshooting: [`docs/informacoes/CLINE_SETUP.md`](docs/informacoes/CLINE_SETUP.md).

## Cross-Repository Contracts

O item **Cross-Repository** publica um contrato JSON versionavel para que repos
consumidores validem compatibilidade antes de atualizar o LLMrouter. O snapshot
inclui endpoints, schema resumido de requests/responses, catalogo de modelos e
roles de roteamento disponiveis.

O repositorio central planejado e `Vieli-Tech/phoenix_versions`. Cada projeto
deve ter uma pasta propria e os JSONs vigentes ficam na raiz dessa pasta. A CLI
resolve o nome da pasta de forma case-insensitive; por exemplo, `llmrouter`,
`LLMRouter` e `LLMROUTER` apontam para a mesma pasta existente.

Exportar o contrato atual:

```bash
make contracts-export
```

Exportar direto para o repositorio central:

```bash
llmrouter export-contracts \
  --contracts-root ../phoenix_versions \
  --project llmrouter \
  --filename llmrouter.contract.json
```

Publicar direto no GitHub usando `GITHUB_TOKEN` do `.env`:

```bash
make contracts-publish
```

ou:

```bash
llmrouter publish-contracts \
  --repo https://github.com/Vieli-Tech/phoenix_versions.git \
  --project llmrouter \
  --filename llmrouter.contract.json
```

Comparar um snapshot anterior com o atual, falhando em breaking changes:

```bash
make contracts-check \
  PREVIOUS_CONTRACT=contracts/previous.llmrouter.contract.json \
  CONTRACT=contracts/llmrouter.contract.json
```

Ver diferencas sem falhar:

```bash
make contracts-diff \
  PREVIOUS_CONTRACT=contracts/previous.llmrouter.contract.json \
  CONTRACT=contracts/llmrouter.contract.json
```

Tambem e possivel chamar a CLI diretamente:

```bash
llmrouter export-contracts --output contracts/llmrouter.contract.json
llmrouter check-contracts old.json new.json
llmrouter diff-contracts old.json new.json
```

O `BreakingChangeDetector` marca como **breaking** remocao de endpoint, modelo ou
role, mudanca de metodo/schema de endpoint, troca de provider/modelo interno,
remocao de capability e reducao de janela de contexto. Adicoes de endpoints,
modelos, roles, capabilities ou aumento de contexto sao tratadas como
compativeis.

## Routing Preference

Por padrao, o LLMrouter usa a estrategia `cost`. Primeiro ele escolhe o tier e
as capabilities necessarias para a tarefa; dentro desses candidatos, prefere o
menor custo. Quando os custos numericos do catalogo empatam ou estao zerados, o
desempate segue a ordem comercial atual:

```text
Zhipu -> Ollama -> NVIDIA
```

Para variantes do mesmo modelo hospedadas por mais de um provedor, o catalogo
aceita `model_family`. O roteador primeiro classifica a capacidade para a
tarefa e depois escolhe, dentro da mesma familia, a menor oferta de custo;
quando os custos empatam, aplica `provider_cost_order`. Assim,
`zhipu/glm-5.3-flash` pode ter prioridade sobre
`ollama/glm-5.3-flash:cloud` sem permitir que um modelo barato de outra
familia desloque um modelo mais adequado para a tarefa.

Para trocar a estrategia:

```env
LLMROUTER_ROUTING__STRATEGY=quality
```

Tambem existe um painel CLI para configurar a priorizacao e ver estatisticas:

```bash
make panel
```

No menu `Logs & Stats` selecione `Usage report` para consultar as ultimas 6
horas, incluindo requisicoes por modelo, estrategia/tier de roteamento,
latencia, tokens, custo e uso de RAG/memoria. O relatorio usa as observacoes
persistidas em `data/llmrouter.db`; registros antigos sem esses metadados sao
exibidos como `unknown`.

Ver somente o resumo atual:

```bash
make panel-stats
```

Alterar configuracoes sem menu interativo:

```bash
llmrouter panel --set-strategy cost
llmrouter panel --set-fallback-count 3
llmrouter panel --set-provider-cost-order nvidia,zai,ollama
```

O painel grava essas preferencias no `.env`:

```env
LLMROUTER_ROUTING__STRATEGY=cost
LLMROUTER_ROUTING__FALLBACK_COUNT=3
LLMROUTER_ROUTING__PROVIDER_COST_ORDER=["nvidia", "zai", "ollama"]
```

### Prioridade por horário de preço do DeepSeek

Em rotas `auto`, o DeepSeek é mantido como fallback, mas passa para depois dos
outros provedores durante o horário de pico em Pequim. A faixa padrão considera
`00:30–08:30` como off-peak nos dias úteis. Desde `2026-08-23`, sábado e domingo
são off-peak durante o dia inteiro. Escolhas explícitas de modelo não são
alteradas.

Todos os valores podem ser sobrescritos no `.env`:

```env
LLMROUTER_ROUTING__DEEPSEEK_PRICING__ENABLED=true
LLMROUTER_ROUTING__DEEPSEEK_PRICING__TIMEZONE=Asia/Shanghai
LLMROUTER_ROUTING__DEEPSEEK_PRICING__OFF_PEAK_START=00:30
LLMROUTER_ROUTING__DEEPSEEK_PRICING__OFF_PEAK_END=08:30
LLMROUTER_ROUTING__DEEPSEEK_PRICING__WEEKEND_OFF_PEAK_FROM=2026-08-23
```

### Cooldown por provedor, nuvem e modelo

O escopo do cooldown depende da falha:

| Origem da falha | Escopo bloqueado |
| --- | --- |
| API direta (DeepSeek, Z.AI, OpenAI ou Gemini) | Todos os modelos daquele provider |
| Modelo `ollama/*:cloud` | Todos os modelos Ollama Cloud; modelos Ollama locais continuam disponíveis |
| Modelo Ollama local | Somente aquele modelo local |
| Falha ao conectar ao Ollama | Todos os modelos atendidos pelo endpoint que falhou |
| Ollama Cloud responde `401` | Somente os modelos Cloud atendidos pelo Ollama |
| Modelo ausente (`404`) | Somente o modelo, temporariamente |
| Modelo retirado (`410` ou resposta explícita de retirada) | Somente o modelo, removido do roteamento até reiniciar o processo |

Quando a conexão com o Ollama falha ou um modelo Cloud retorna `401`, o
roteador usa o fallback disponível e retira temporariamente o escopo afetado do
`auto`. Depois de 60 segundos, a próxima requisição de chat dispara um canário
em segundo plano. Um canário bem-sucedido libera o escopo para as próximas
requisições. O intervalo é configurável por
`LLMROUTER_ROUTING__OLLAMA_FAILURE_COOLDOWN_SECONDS`. Se todos os modelos
estiverem em cooldown, a requisição `auto` retorna `503` enquanto a verificação
em segundo plano pode restaurar o catálogo disponível.

Com `LLMROUTER_PROVIDERS__OLLAMA__LOCAL_BASE_URL` apontando para um segundo
endpoint, conexões de modelos locais e Cloud têm cooldowns independentes.

Para usar modelos Cloud pelo daemon local, autentique o Ollama com
`ollama signin` no ambiente em que o daemon roda. A chave `OLLAMA_API_KEY`
autentica chamadas diretas ao endpoint hospedado pela Ollama.
[Autenticação do Ollama](https://docs.ollama.com/api/authentication)

Rate limits e limites de uso usam 10 minutos por padrão; se a resposta informar
um horário ou duração de reset, esse prazo é respeitado. Depois do prazo, a
requisição continua sendo respondida pelo fallback enquanto um canário curto
verifica o provider em segundo plano. Se falhar, o cooldown padrão do novo
canário é de 60 minutos.

Erros de saldo/créditos insuficientes (`402` ou mensagem explícita de créditos
em uma resposta `429`) usam no mínimo 1 hora antes do primeiro canário e no
mínimo 6 horas depois de um canário que confirme que o saldo continua insuficiente.
Um prazo de recuperação posterior informado pelo provider prevalece. Esses
tempos têm configuração própria:

```env
LLMROUTER_ROUTING__QUOTA_COOLDOWN_SECONDS=600
LLMROUTER_ROUTING__QUOTA_PROBE_RETRY_SECONDS=3600
LLMROUTER_ROUTING__CREDIT_COOLDOWN_SECONDS=3600
LLMROUTER_ROUTING__CREDIT_PROBE_RETRY_SECONDS=21600
LLMROUTER_ROUTING__QUOTA_PROBE_MAX_TOKENS=32
```

## Local Server

> **Importante:** Este projeto usa *src layout* (`src/llmrouter/`). Portanto, o
> comando deve incluir `PYTHONPATH=src` ou o pacote deve ser instalado antes.

### Opção 1 — Instalar o pacote (recomendado para desenvolvimento)

```bash
pip install -e .          # ou: make install-dev  (inclui deps de dev)
llmrouter                 # usa o entrypoint, porta 12345 por padrão
```

### Opção 2 — Rodar com PYTHONPATH (sem instalar)

```bash
PYTHONPATH=src python -m uvicorn llmrouter.main:app --host 0.0.0.0 --port 12345
```

### Workers

Para distribuir requests entre múltiplos núcleos, rode o LLMrouter com múltiplos
workers Uvicorn:

```bash
llmrouter --workers 4
```

ou:

```bash
make run WORKERS=4
```

Tambem e possivel configurar por ambiente:

```env
LLMROUTER_SERVER__WORKERS=4
```

Use `--reload` apenas em desenvolvimento; reload e múltiplos workers não rodam
juntos. Workers aumentam concorrência entre requests, mas uma única request
CPU-bound ainda pode ocupar um núcleo enquanto estiver sendo processada.

### Atalhos via Makefile

| Comando          | Descrição                                  |
| ---------------- | ------------------------------------------ |
| `make help`      | Lista todos os comandos disponíveis        |
| `make install`   | Instala o pacote em modo editável          |
| `make install-dev` | Instala com dependências de desenvolvimento |
| `make run`       | Inicia o servidor (porta 12345, use `WORKERS=4`) |
| `make run-reload`| Inicia com auto-reload                     |
| `make panel` | Abre painel CLI de roteamento e estatisticas |
| `make panel-stats` | Mostra estatisticas do painel CLI |
| `make contracts-export` | Exporta contrato cross-repository em JSON |
| `make contracts-check` | Valida compatibilidade entre snapshots |
| `make contracts-diff` | Mostra diferencas entre snapshots |
| `make contracts-publish` | Publica contrato vigente no repo GitHub central |
| `make test`      | Executa os testes                          |
| `make lint`      | Executa o linter (ruff)                    |
| `make format`    | Formata o código                           |

A porta padrão é `12345` e pode ser alterada via variável de ambiente
`LLMROUTER_SERVER__PORT` ou pelo parâmetro `PORT` do Makefile (`make run PORT=8080`).

### Logs

Se o LLMrouter estiver instalado como serviço systemd chamado `llmrouter`, acompanhe
os logs em tempo real com:

```bash
journalctl -u llmrouter -f
```

Para ver as últimas linhas e continuar acompanhando:

```bash
journalctl -u llmrouter -n 100 -f
```
