---
name: dev-pipeline
description: Conduz desenvolvimento de funcionalidades e correções com projeto executivo, decisão de arquitetura, TDD protegido, QA independente e aceite do PO. Use para entregas completas diretamente no Hermes com LLMrouter ou com execução opcional no PRecog. Para consultas, revisão avulsa ou planejamento isolado, limite-se ao pedido.
---

# Desenvolvimento orientado a critérios de aceite

O Hermes que recebeu o pedido é o coordenador. Use execução direta por padrão. Leia [execução](execucao.md) antes de delegar. Escolha um único executor por solicitação. Se recebeu uma única fase delegada, execute só essa fase e respeite seu contrato de saída. Preserve autorizações, limites e estado do executor. Em PRecog use o request_id e base_sha existentes. Localmente identifique a execução e a revisão inicial, preserve alterações do usuário e mantenha evidências fora do patch e da memória compartilhada.

## Delegação por papel

Para cada fase use `delegate_task` com uma sessão filha e o parâmetro `option` igual ao nome da skill na configuração ativa de model_map. Exemplo de tarefa individual em `tasks` — `[{"option":"dev-po","goal":"Carregue dev-po via skill_view e elabore o projeto executivo.","context":"Pedido e referências autorizadas"}]`. O [mapa de exemplo](model-map.example.yaml) serve apenas para instalação. Preserve a rota efetiva configurada no host. Instrua o filho a carregar a skill indicada via skill_view antes de trabalhar. Inclua objetivo, revisão, escopo de escrita, critérios, artefatos necessários e formato de retorno. Não carregue todas as skills na conversa principal. Se o filho não conseguir carregar a skill, informe a limitação. Uma mudança de instruções na mesma sessão não garante troca de modelo.

Use a configuração de [execução](execucao.md). Com model_map o modelo é escolhido antes da primeira inferência. Em cada chamada use o task_role da metadata quando o cliente suportar. Em modo dinâmico com model auto no gateway, envie llmrouter.project e task_role em JSON ou diretivas na primeira linha da mensagem efetiva. Exemplo para testes em LLMrouter — `{{p:LLMrouter}} {{t:test_generation}}`. A metadata é uma convenção destas skills e depende do coordenador ou adaptador para ser transmitida. Registre rota, modelo efetivo e fallback. Não presuma que o nome da rota comprova o modelo final.

## Sequência e condições de avanço

1. Chame `dev-po` com pedido e referências. Resolva ambiguidades materiais e preserve a autoridade de aprovação do usuário.
2. Chame `dev-architecture` com o projeto executivo. Congele projeto, critérios, ADR e fatias em plan.json conforme [registros](registros.md). Mudanças nos critérios exigem revisão e revalidação.
3. Para cada fatia, valide baseline e chame `dev-tests`. Confirme RED comportamental contra a base e proteja os testes originais no host.
4. Chame `dev-code` somente após RED. Verifique GREEN. Se houver divergência de teste, volte a `dev-tests`. Chame `dev-refactor` para avaliar e aplicar melhorias justificadas após GREEN.
5. Reaplique os testes protegidos ao candidato completo com arquivos novos. Execute regressão, lint, tipos e contratos aplicáveis. Registre comandos, resultados e limitações. Quando houver impacto em segurança ou privacidade, chame `dev-security` e trate riscos bloqueantes antes do QA.
6. Chame `dev-qa` em sessão limpa sem conversa do desenvolvimento nem memória dos rascunhos. Envie base, patch, critérios, contratos e ambiente reproduzível. Confira se a família efetiva difere de todas as usadas na implementação e refatoração, inclusive fallback. Sem comprovação deixe pendente. Para defeitos novos retorne a RED. Respeite o orçamento do host e pare se não houver progresso.
7. Após QA aprovado chame `dev-acceptance` para verificar as demonstrações na mesma revisão. Registre a autoridade de aceite. Nova alteração do patch invalida QA e aceite.

Confira [registros](registros.md) e reporte valor entregue, matriz CA → teste → demonstração → decisão, riscos, custo disponível e pendências. Se faltar capacidade, entregue as fases verificáveis e identifique as demais como pendentes. Não simule independência, publicação ou aprovação humana.
