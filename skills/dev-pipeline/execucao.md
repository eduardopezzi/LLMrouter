# Execução direta no Hermes

O usuário pede uma entrega ao Hermes e acompanha a mesma conversa até o parecer de produto. O Hermes mantém o plano e decide qual etapa executar. O LLMrouter seleciona modelos a cada chamada. O PRecog é opcional.

> Desenvolva no LLMrouter uma opção para limitar o custo por solicitação. Use a documentação do gateway como referência. Preserve os clientes existentes. Execute direto no Hermes e me mostre o cenário de limite excedido antes do aceite.

## Decisão de arquitetura

| Alternativa | Ganho | Limitação | Quando usar |
| --- | --- | --- | --- |
| Hermes direto | Pode trabalhar com alterações locais e sem fila externa | O host precisa manter evidências e isolamento | Padrão para desenvolvimento interativo |
| Hermes chama PRecog | Fila durável, watchdog, validação protegida e recuperação existentes | Depende de versão acessível ao servidor, autenticação e política de publicação | Trabalho assíncrono autorizado com essas necessidades |
| Novo serviço de orquestração | Controle próprio de agendamento | Duplica fila, autorização e recuperação | Reavaliar se surgirem múltiplos executores sem contrato comum |

### Caminho direto

1. Confira ferramentas do Hermes para arquivos, comandos, delegação, seleção de modelo e telemetria. Sem delegação, avance no trabalho autorizado e deixe o QA independente pendente. Se o usuário exigir zero comunicação com PRecog, confira também se o gateway usado desativa o publicador de observações (LLMROUTER_PRECOG__ENABLED=false) e quaisquer integrações indiretas. Use uma instância apropriada sem alterar o servidor compartilhado.
2. Reserve diretório privado por execução fora do repositório. Registre fase, revisão, hashes e última evidência válida após cada etapa. Em retomada compare a base e os arquivos antes de reaproveitar trabalho. Registre alterações locais relevantes em uma cópia isolada. Um worktree a partir de HEAD sozinho as perderia.
3. Siga [a skill](SKILL.md). O coordenador mantém a cópia original dos testes e os reaplica em ambiente limpo. Dê escrita do código apenas ao Dev, com testes protegidos. Use QA em sessão separada e cópia descartável. Se não houver separação efetiva, não ateste isolamento. A skill descreve o processo. Permissões de arquivos, isolamento de memória e proteção de testes dependem do ambiente.
4. Faça a conferência de [registros](registros.md) e apresente o patch e a demonstração ao PO. Aceite de agente é parecer consultivo quando o usuário reservou a decisão.

### Caminho opcional via PRecog

Use apenas quando solicitado ou autorizado pela política do projeto. O Hermes fecha plano e ADR e delega uma vez a execução técnica. Um executor que recebeu uma fase nunca reenvia a tarefa ao PRecog. Evite duplicar trabalho ou trocar de executor durante falhas de comunicação.

O webhook local em `PRecog/src/server/webhook.py` já recebe `POST /internal/implementation/requests`. O adaptador do host deve autenticar como a TUI e passar repository, task (até 12 mil caracteres, com critérios e decisão), allowed_paths e implementation_mode. Não coloque credenciais no prompt. Confira base e política de publicação antes de enviar. O payload atual não fixa base_sha nem desliga publicação por pedido.

HTTP 202 indica enfileiramento. Guarde request_id e reconcilie antes de repetir um envio incerto. Para automatizar a volta ao Hermes, falta conectar consulta autenticada de estado e coleta de patch, resultados e modelos efetivos. O QA sênior é opcional no pipeline existente. Confira se foi executado. Se o PO deve decidir antes da abertura de PR, use execução sem publisher ou integre a aprovação antes de publisher.publish em `src/implementation/pipeline.py`. Até lá, prefira o caminho direto para esse requisito.

## Piloto e escolha dos modelos

No catálogo local, candidatos para o piloto incluem `ollama/deepseek-v4-pro:cloud` em architecture, `ollama/qwen3-coder:480b-cloud` em test_generation, `ollama/glm-5.2:cloud` em fix e `ollama/kimi-k2.7-code:cloud` em review. Confirme disponibilidade, ferramentas e política de dados antes do uso. A preferência textual por modelo só atua com model auto. Para QA, confira a família após cada fallback.

Compare em tarefas históricas com solução oculta, mesma base e orçamento. Meça regressões detectadas pelos testes, sucesso do Dev na primeira validação, defeitos conhecidos detectados pelo QA e falsos positivos. Entre opções que atendem a qualidade e privacidade, escolha por custo por entrega aceita e tempo total. Revise os resultados antes de fixar modelos.

## Ativação no Hermes

Disponibilize as nove pastas dev-* e a pasta develop como skills irmãs no diretório de skills do perfil. No Hermes, use `/develop <pedido>` para abrir o pipeline. Se preferir, envie `/develop` e descreva a tarefa na conversa. Confirme descoberta também nos filhos e acesso a skill_view. Configure no perfil um provedor compatível com a API do LLMrouter, com credenciais mantidas no host. Confira a versão e a disponibilidade do plugin oficial advanced-delegation conforme a [documentação de delegação](https://hermesagent.com/docs/user-guide/features/delegation).

No perfil do coordenador, substitua o marcador de provider no [exemplo](model-map.example.yaml) pelo identificador real do gateway e mescle as opções com a configuração existente, preservando rotas alheias. Também é possível usar `hermes delegation config` nas versões compatíveis. O backend model_map afeta as delegações do perfil. Prefira um perfil dedicado quando existirem outros fluxos. O exemplo fixa candidatos para o piloto e não requer criar um perfil por papel. Para isolar credenciais e permissões por agente, avalie profile_routes.

Teste primeiro uma delegação somente de leitura para dev-architecture. Verifique a skill carregada, a rota devolvida e o modelo servido nos logs do gateway. Se usar um papel avulso com modelo próprio, delegue pela mesma rota. Abrir apenas o SKILL.md na sessão corrente preserva o modelo dessa sessão.

 Valide primeiro numa cópia descartável com um bug conhecido. Exija RED reproduzido, GREEN, rejeição de um candidato deliberadamente incompleto e aceite apenas do corrigido. O bundle protegido do PRecog tem lista própria de skills e não é necessário para a execução direta.
