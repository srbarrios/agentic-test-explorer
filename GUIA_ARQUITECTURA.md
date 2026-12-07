# Guia Completa de Arquitectura: Agentic Test Explorer

## Tabla de Contenidos

1. [Vision General del Proyecto](#1-vision-general-del-proyecto)
2. [Fundamentos Teoricos: LangChain y LangGraph](#2-fundamentos-teoricos-langchain-y-langgraph)
3. [El Grafo de Estados (StateGraph)](#3-el-grafo-de-estados-stategraph)
4. [Nodos, Aristas y Enrutamiento Condicional](#4-nodos-aristas-y-enrutamiento-condicional)
5. [El Patron Supervisor-Worker (Swarm)](#5-el-patron-supervisor-worker-swarm)
6. [El Estado Compartido: AgentState](#6-el-estado-compartido-agentstate)
7. [Herramientas (Tools) y el Decorador @tool](#7-herramientas-tools-y-el-decorador-tool)
8. [El Motor de Navegador: Record-and-Translate](#8-el-motor-de-navegador-record-and-translate)
9. [Los Modelos de Lenguaje (LLM): Proveedores Multiples](#9-los-modelos-de-lenguaje-llm-proveedores-multiples)
10. [Persistencia: Checkpoints y Store](#10-persistencia-checkpoints-y-store)
11. [El Sistema de Memoria de 4 Niveles](#11-el-sistema-de-memoria-de-4-niveles)
12. [Integraciones Externas: MCP y Skills](#12-integraciones-externas-mcp-y-skills)
13. [Las Misiones: Formato YAML y Enrutamiento](#13-las-misiones-formato-yaml-y-enrutamiento)
14. [Generacion de Tests desde Pull Requests](#14-generacion-de-tests-desde-pull-requests)
15. [Flujo de Ejecucion Completo](#15-flujo-de-ejecucion-completo)
16. [Patrones Arquitectonicos Clave](#16-patrones-arquitectonicos-clave)
17. [Glosario](#17-glosario)
18. [Referencias y Documentacion Oficial](#18-referencias-y-documentacion-oficial)

---

## 1. Vision General del Proyecto

### Que es Agentic Test Explorer?

Es un framework de **QA exploratorio autonomo** que utiliza agentes de inteligencia artificial para testear aplicaciones web de forma automatica. En lugar de escribir tests manuales, defines "misiones" en lenguaje natural y los agentes de IA navegan la aplicacion buscando bugs, como lo haria un tester humano con diferentes personalidades.

### Analogia para entenderlo

Imagina que contratas un equipo de testers QA:

- **Un usuario novato** que nunca ha visto la aplicacion
- **Un usuario experto** que conoce todos los atajos
- **Un "hacker" travieso** que intenta romper todo

Cada uno tiene su propia personalidad y estrategia de testing. Un **supervisor** les asigna tareas y decide quien testea que. Este proyecto replica exactamente ese equipo, pero con agentes de IA.

### Arquitectura de Alto Nivel

```
                    +------------------+
                    |   Misiones YAML  |
                    |  (lenguaje nat.) |
                    +--------+---------+
                             |
                    +--------v---------+
                    |      main.py     |
                    |  (CLI / Dispatch)|
                    +--------+---------+
                             |
              +--------------+--------------+
              |                             |
    +---------v---------+       +-----------v-----------+
    |   Standard Graph  |       |    Advanced Graph     |
    |   (3 personas)    |       |   (5 personas + exp.) |
    +---------+---------+       +-----------+-----------+
              |                             |
    +---------v-----------------------------v---------+
    |               SUPERVISOR NODE                    |
    |  (LLM decide que agente actua siguiente)         |
    +--+-------+--------+--------+--------+--------+--+
       |       |        |        |        |        |
       v       v        v        v        v        v
    [Agent1] [Agent2] [Agent3] [Agent4] [Agent5] [Explorer]
       |       |        |        |        |        |
       +-------+--------+--------+--------+--------+
                         |
              +----------v-----------+
              |   Browser Engine     |
              |  (Playwright)        |
              |  JSON intent -> exec |
              +----------+-----------+
                         |
              +----------v-----------+
              |   Action Tape        |
              |  (JSONL inmutable)   |
              +----------+-----------+
                         |
              +----------v-----------+
              |  .spec.ts generado   |
              |  (reproducible)      |
              +----------------------+
```

### Tecnologias Principales

| Tecnologia | Rol en el Proyecto | Documentacion |
|---|---|---|
| **LangGraph** | Orquestacion del grafo de agentes | [docs.langchain.com/oss/python/langgraph](https://docs.langchain.com/oss/python/langgraph/graph-api) |
| **LangChain** | Abstraccion de LLMs y herramientas | [docs.langchain.com/oss/python/langchain](https://docs.langchain.com/oss/python/langchain/tools) |
| **Playwright** | Automatizacion del navegador | [playwright.dev/python](https://playwright.dev/python/) |
| **Claude / Gemini** | Modelos de lenguaje (cerebro) | [docs.anthropic.com](https://docs.anthropic.com) / [ai.google.dev](https://ai.google.dev) |
| **MCP** | Protocolo de contexto para herramientas externas | [github.com/langchain-ai/langchain-mcp-adapters](https://github.com/langchain-ai/langchain-mcp-adapters) |

---

## 2. Fundamentos Teoricos: LangChain y LangGraph

### Que es LangChain?

**LangChain** es un framework de Python que facilita la construccion de aplicaciones sobre modelos de lenguaje (LLMs). Proporciona abstracciones para:

- **Chat Models:** Interfaces unificadas para distintos proveedores de LLM (Claude, GPT, Gemini, etc.)
- **Tools (Herramientas):** Funciones que el LLM puede "decidir llamar" durante su razonamiento
- **Chains:** Secuencias de pasos (prompt -> LLM -> parser -> accion)
- **Agents:** Sistemas donde el LLM elige dinamicamente que herramientas usar

> **Documentacion oficial:** [docs.langchain.com/oss/python/langchain](https://docs.langchain.com/oss/python/langchain/tools)

### Que es LangGraph?

**LangGraph** es una libreria construida *sobre* LangChain que permite definir flujos de trabajo como **grafos de estados**. Mientras que LangChain proporciona las piezas (LLMs, tools, prompts), LangGraph las conecta en flujos complejos con ciclos, bifurcaciones y persistencia.

**Analogia:** Si LangChain son los ladrillos, LangGraph es el plano del edificio.

**Conceptos clave de LangGraph:**

| Concepto | Descripcion | Analogia |
|---|---|---|
| **StateGraph** | El contenedor del flujo de trabajo | El tablero de un juego de mesa |
| **State (Estado)** | Los datos compartidos entre nodos | Las fichas y marcadores del juego |
| **Node (Nodo)** | Una funcion que transforma el estado | Un turno de juego |
| **Edge (Arista)** | Una conexion entre nodos | Las reglas de avance |
| **Conditional Edge** | Una conexion que depende del estado | "Si sacas 6, ve a..." |
| **Checkpointer** | Persistencia del estado entre ejecuciones | Guardar la partida |
| **Store** | Memoria a largo plazo entre hilos | La memoria del jugador |

> **Documentacion oficial:** [docs.langchain.com/oss/python/langgraph/graph-api](https://docs.langchain.com/oss/python/langgraph/graph-api)

### La Relacion entre Ambos

```
+----------------------------------------------------------+
|                      LangGraph                            |
|  +----------------------------------------------------+  |
|  |  StateGraph + Nodes + Edges + Checkpointer + Store |  |
|  |                                                    |  |
|  |  Usa internamente:                                 |  |
|  |  +----------------------------------------------+  |  |
|  |  |               LangChain                      |  |  |
|  |  |  ChatAnthropic | ChatGoogleGenerativeAI      |  |  |
|  |  |  @tool decorator | StructuredTool             |  |  |
|  |  |  BaseMessage | HumanMessage | AIMessage       |  |  |
|  |  +----------------------------------------------+  |  |
|  +----------------------------------------------------+  |
+----------------------------------------------------------+
```

---

## 3. El Grafo de Estados (StateGraph)

### Teoria: Que es un StateGraph?

Un `StateGraph` es la pieza central de LangGraph. Es un **grafo dirigido** donde:

- Cada **nodo** es una funcion asincrona que recibe el estado actual y devuelve actualizaciones
- Cada **arista** conecta nodos y define el orden de ejecucion
- El **estado** es un diccionario tipado (`TypedDict`) compartido entre todos los nodos

El modelo de ejecucion esta inspirado en **Pregel** (el sistema de Google para procesamiento de grafos a gran escala): los nodos se ejecutan en "super-pasos" y el estado se actualiza entre cada paso.

### Como se crea un StateGraph

```python
from langgraph.graph import StateGraph, END

# 1. Definir el esquema de estado
class MiEstado(TypedDict):
    mensajes: list
    siguiente_nodo: str

# 2. Crear el grafo
workflow = StateGraph(MiEstado)

# 3. Agregar nodos
workflow.add_node("nodo_a", funcion_a)
workflow.add_node("nodo_b", funcion_b)

# 4. Agregar aristas
workflow.add_edge("nodo_a", "nodo_b")
workflow.add_edge("nodo_b", END)

# 5. Definir punto de entrada
workflow.set_entry_point("nodo_a")

# 6. Compilar
app = workflow.compile()
```

### En este proyecto: `compile_swarm()` (`graph_base.py`)

Este proyecto no usa un grafo simple, sino un **grafo ciclico** donde el Supervisor puede redirigir la ejecucion a diferentes agentes multiples veces. Veamos como se construye:

```python
# Archivo: src/agentic_explorer/orchestration/graph_base.py

def compile_swarm(workflow, agent_registry: dict, checkpointer, store=None):
    """Wire agents -> Summarizer -> Supervisor -> conditional routing -> END"""
    from langgraph.graph import END

    agent_names = tuple(agent_registry.keys())

    # 1. Agregar el nodo Summarizer (compresion de mensajes)
    workflow.add_node("Summarizer", make_summarizer_node())

    # 2. Cada agente -> Summarizer (despues de actuar, se resumen mensajes)
    for agent_name in agent_names:
        workflow.add_edge(agent_name, "Summarizer")

    # 3. Summarizer -> Supervisor (el supervisor decide el siguiente paso)
    workflow.add_edge("Summarizer", "Supervisor")

    # 4. Supervisor -> agente O fin (enrutamiento condicional)
    route_map = {name: name for name in agent_names}
    route_map["FINISH"] = END

    workflow.add_conditional_edges(
        "Supervisor",                          # nodo origen
        lambda state: state["next_agent"],     # funcion de decision
        route_map,                             # mapa de destinos
    )

    # 5. El Supervisor es el punto de entrada
    workflow.set_entry_point("Supervisor")

    # 6. Compilar con persistencia
    return workflow.compile(checkpointer=checkpointer, store=store)
```

### Diagrama del grafo resultante

```
                    ENTRY
                      |
                      v
               +------+------+
               |  SUPERVISOR  |  <--- Decide que agente actua
               +------+------+
                      |
         +-----conditional_edges------+
         |            |               |
         v            v               v
   +-----------+ +-----------+  +-----------+
   | Agent #1  | | Agent #2  |  | Agent #N  |     "FINISH" -> END
   +-----------+ +-----------+  +-----------+
         |            |               |
         +------------+---------------+
                      |
                      v
              +--------------+
              | SUMMARIZER   |  <--- Comprime mensajes viejos
              +--------------+
                      |
                      v
               (vuelve a SUPERVISOR)
```

Este es un **grafo ciclico**: el Supervisor redirige a un agente, este actua, se resumen los mensajes, y el Supervisor vuelve a decidir. El ciclo continua hasta que el Supervisor decide `"FINISH"`.

> **Documentacion oficial sobre StateGraph:** [reference.langchain.com/python/langgraph/graph/state/StateGraph](https://reference.langchain.com/python/langgraph/graph/state/StateGraph)

---

## 4. Nodos, Aristas y Enrutamiento Condicional

### Teoria: Nodos

Un **nodo** en LangGraph es simplemente una funcion (sincrona o asincrona) que:

1. **Recibe** el estado actual como parametro
2. **Ejecuta** logica (llamar a un LLM, consultar una BD, ejecutar una herramienta...)
3. **Retorna** un diccionario con las claves del estado que quiere actualizar

```python
# Ejemplo basico de un nodo
async def mi_nodo(state: AgentState) -> dict:
    # Leer del estado
    mensajes = state["messages"]

    # Hacer algo
    resultado = await procesar(mensajes)

    # Retornar SOLO las claves que cambian
    return {"messages": [resultado]}
```

**Regla importante:** Un nodo NO necesita retornar todas las claves del estado. Solo retorna las que modifica. LangGraph se encarga de mergear las actualizaciones con el estado existente.

### Teoria: Aristas

LangGraph soporta dos tipos de aristas:

#### 1. Aristas Estaticas (`add_edge`)

Siempre van de A a B, sin condiciones:

```python
workflow.add_edge("new_user_agent", "Summarizer")
# Despues de que new_user_agent termine, SIEMPRE va a Summarizer
```

En este proyecto, todos los agentes tienen una arista estatica hacia el Summarizer:

```python
# graph_base.py, compile_swarm()
for agent_name in agent_names:
    workflow.add_edge(agent_name, "Summarizer")
```

#### 2. Aristas Condicionales (`add_conditional_edges`)

La decision de a donde ir depende del estado:

```python
workflow.add_conditional_edges(
    "Supervisor",                          # Nodo origen
    lambda state: state["next_agent"],     # Funcion que lee el estado
    {                                      # Mapa de destinos
        "new_user_agent": "new_user_agent",
        "power_user_agent": "power_user_agent",
        "adversarial_user_agent": "adversarial_user_agent",
        "FINISH": END,                     # END es una constante especial de LangGraph
    },
)
```

**Como funciona:** Despues de que el nodo `Supervisor` termina, LangGraph llama a la funcion lambda. Si `state["next_agent"]` es `"power_user_agent"`, la ejecucion va al nodo `power_user_agent`. Si es `"FINISH"`, el grafo termina.

### En este proyecto: Los tres tipos de nodos

El proyecto define tres fabricas de nodos en `graph_base.py`:

| Fabrica | Archivo | Proposito |
|---|---|---|
| `make_agent_node()` | graph_base.py | Envuelve un agente compilado como nodo LangGraph |
| `make_supervisor_node()` | graph_base.py | Crea el nodo supervisor que enruta al siguiente agente |
| `make_summarizer_node()` | graph_base.py | Comprime mensajes para evitar desbordamiento de contexto (conserva el prompt de la mision y los 20 mas recientes; un unico resumen determinista entre medias, justo despues del prompt de la mision) |

Los timeouts, reintentos y el manejo de fallos de cada nodo se asocian al registrarlos (`orchestration/resilience.py`); ver seccion 15.

> **Documentacion oficial sobre aristas condicionales:** [reference.langchain.com/python/langgraph/graph/state/StateGraph/add_conditional_edges](https://reference.langchain.com/python/langgraph/graph/state/StateGraph/add_conditional_edges)

---

## 5. El Patron Supervisor-Worker (Swarm)

### Teoria: Patrones Multi-Agente en LangGraph

LangGraph ofrece dos patrones principales para sistemas multi-agente:

#### Patron 1: Supervisor

Un LLM central (el "supervisor") recibe las tareas y delega a agentes especializados. Es como un jefe de equipo que decide quien trabaja en que.

```
     Usuario
        |
        v
   [Supervisor]  <---- LLM que decide
    /    |    \
   v     v     v
[Ag1] [Ag2] [Ag3]
```

> **Documentacion oficial:** [github.com/langchain-ai/langgraph-supervisor-py](https://github.com/langchain-ai/langgraph-supervisor-py)

#### Patron 2: Swarm

No hay supervisor central. Los agentes se pasan el control directamente entre ellos usando `Command(goto=...)`. Es como un equipo auto-organizado.

> **Documentacion oficial:** [github.com/langchain-ai/langgraph-swarm-py](https://github.com/langchain-ai/langgraph-swarm-py)

#### Este proyecto: Supervisor Custom

Este proyecto implementa una **variante personalizada del patron Supervisor**. No usa la libreria `langgraph-supervisor` directamente, sino que construye su propio supervisor con logica adicional:

- **Control de pasos:** Resetea cuando se excede un limite
- **Contexto de memoria:** Inyecta conocimiento de sesiones pasadas
- **Contexto de exploracion:** Informa que areas ya se visitaron

### El Nodo Supervisor: `make_supervisor_node()` (`graph_base.py`)

Veamos como funciona el supervisor paso a paso:

```python
def make_supervisor_node(llm, agent_names, app_url, max_steps, ...):

    # 1. Definir el esquema de respuesta estructurada
    routing_schema = {
        "title": "SupervisorRouting",
        "type": "object",
        "properties": {
            "next": {
                "type": "string",
                "enum": [*agent_names, "FINISH"]  # Solo puede elegir estos valores
            },
        },
        "required": ["next"],
    }

    # 2. Crear un LLM que SOLO responde con JSON valido
    routing_llm = llm.with_structured_output(
        schema=routing_schema,
        method="function_calling"
    )

    async def supervisor_node(state: AgentState, *, store=None) -> dict:
        # 3. Incrementar contador de pasos
        current_step = state.get("step_count", 0) + 1

        # 4. Si se excede el limite, resetear y forzar exploracion nueva
        if current_step > max_steps:
            reset_msg = HumanMessage(content=(
                f"[STEP LIMIT] Navigate back to {app_url} and pick "
                "a COMPLETELY DIFFERENT area."
            ))
            current_step = 1  # Reset

        # 5. Consultar memoria a largo plazo (paginas conocidas, bugs previos)
        if store:
            memory_context = await format_memory_context(store, url_hash)

        # 6. Construir el "brief" de enrutamiento (contexto compacto)
        routing_context = _build_routing_context(state, extra_messages, memory_context)

        # 7. Pedirle al LLM que decida
        decision = await routing_llm.ainvoke([
            SystemMessage(content=supervisor_prompt),
            HumanMessage(content=f"...{routing_context}...\nWhich agent should act next?")
        ])

        # 8. Retornar la decision
        return {"next_agent": decision["next"], "step_count": current_step}

    return supervisor_node
```

**Punto clave:** El metodo `with_structured_output()` fuerza al LLM a responder **solo** con un JSON que contenga la clave `"next"` con uno de los valores permitidos. Esto elimina la ambiguedad: el LLM no puede inventar agentes que no existen.

### Los dos tipos de grafos

El proyecto define dos grafos ("niveles") segun la complejidad de la mision. Ambos los construye la misma funcion, `build_graph(..., tier=...)` en `orchestration/graph.py`, a partir del registro unico de personas de `orchestration/personas.py` (`PERSONAS`). Cada mision indica su nivel con el campo `graph:` (ver seccion 13).

#### Nivel estandar: 3 Personas

| Agente | Rol | Enfoque |
|---|---|---|
| `new_user_agent` | Usuario Novato | Onboarding, descubrimiento, estados por defecto |
| `power_user_agent` | Usuario Experto | Atajos, operaciones masivas, filtros avanzados |
| `adversarial_user_agent` | Chaos Monkey | Inputs invalidos, inyeccion SQL, clics rapidos |

#### Nivel avanzado: 5 agentes (4 personas + el Explorador autonomo)

| Agente | Rol | Enfoque |
|---|---|---|
| `accessibility_user_agent` | Accesibilidad | WCAG, navegacion por teclado, lectores de pantalla |
| `data_heavy_user_agent` | Datos Pesados | Archivos grandes, muchos registros, performance |
| `impatient_user_agent` | Usuario Impaciente | Cancelar a mitad, refrescar durante envios, race conditions |
| `returning_user_agent` | Usuario que Vuelve | Sesiones caducadas, paginas cacheadas, tokens expirados |
| `explorer_agent` | Explorador Autonomo | Chaos total: filtros, dropdowns, toggles, valores limite |

### Como se construye un agente

Cada agente se crea con `create_agent()` de LangChain, que recibe un LLM, herramientas y un prompt de sistema. El prompt sale de la entrada de la persona en el registro:

```python
# orchestration/graph.py (build_graph)
for persona in personas_for_tier(tier):
    system_prompt = persona.system_prompt(            # Personalidad del agente
        app_name=app.name, app_url=app.url,
        app_description=app.description, supplement=supplement,  # memoria aprendida
    )
    agent_registry[persona.name] = create_agent(
        llm,
        tools=tools,                                  # Conjunto de herramientas compartido
        system_prompt=SystemMessage(content=system_prompt),
    )
```

El prompt de sistema combina:
- **Rol:** "You are the New User / First-Timer Persona"
- **Contexto de app:** "The application under test is 'Uyuni', accessible at ..."
- **Enfoque:** "Test onboarding, discoverability, default states..."
- **Reglas del navegador:** BROWSER_AGENT_RULES (politica de selectores, acciones permitidas, etc.)

---

## 6. El Estado Compartido: AgentState

### Teoria: TypedDict y Reducers

En LangGraph, el estado compartido se define como un `TypedDict` de Python. Cada campo puede tener un **reducer** (funcion reductora) que determina como se combinan las actualizaciones.

**Sin reducer:** La actualizacion simplemente **sobreescribe** el valor anterior.

**Con reducer:** La funcion reducer recibe `(valor_antiguo, valor_nuevo)` y devuelve el valor combinado.

```python
from typing import Annotated
import operator

class MiEstado(TypedDict):
    # Con reducer operator.add: las listas se CONCATENAN
    mensajes: Annotated[list, operator.add]

    # Sin reducer: el valor se SOBREESCRIBE
    nombre: str
```

### En este proyecto: AgentState (graph_base.py)

```python
class AgentState(TypedDict):
    # Mensajes del chat. Reducer: add_messages -> se acumulan, un id repetido reemplaza
    # el mensaje y un RemoveMessage lo elimina
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # Nombre del siguiente agente. Sin reducer -> se sobreescribe
    next_agent: str

    # Tape de acciones del navegador. Reducer custom -> maximo 50 entradas
    action_tape: Annotated[List[Dict], _bounded_tape_reducer]

    # Contador de pasos. Reducer lambda -> siempre el ultimo valor
    step_count: Annotated[int, lambda _old, new: new]

    # Bugs encontrados. Reducer: operator.add -> se acumulan
    bugs_found: Annotated[List[str], operator.add]

    # URLs visitadas. Reducer: operator.add -> se acumulan
    explored_paths: Annotated[List[str], operator.add]
```

### Explicacion campo por campo

#### `messages` -- Historial de conversacion

```python
messages: Annotated[Sequence[BaseMessage], add_messages]
```

- **Tipo:** Lista de `BaseMessage` (clase base de LangChain para mensajes)
- **Reducer:** `add_messages` -- cada nodo puede agregar mensajes y estos se anaden al historial; un mensaje cuyo `id` ya existe lo reemplaza, y un `RemoveMessage(id=...)` lo elimina. Eso es lo que permite al Summarizer reducir de verdad el historial: con un `operator.add` simple los `RemoveMessage` se anadian en lugar de borrar nada, y el historial crecia sin limite.
- **Los nodos de agente devuelven solo lo que produjeron.** Un agente compilado devuelve su entrada mas sus mensajes nuevos; devolverlo todo volvia a anadir el historial entero en cada turno y volvia a extraer todos los bugs anteriores.
- **Subtipos de mensaje usados:**
  - `HumanMessage`: La mision del usuario o directivas del supervisor
  - `AIMessage`: Respuestas/razonamiento del LLM
  - `ToolMessage`: Resultados de herramientas ejecutadas
  - `SystemMessage`: Instrucciones del sistema (el resumen comprimido del Summarizer es un `HumanMessage`)
  - `RemoveMessage`: Mensaje especial para eliminar mensajes del historial (usado por el Summarizer)

#### `next_agent` -- Enrutamiento

```python
next_agent: str
```

- **Sin reducer** -- el Supervisor lo sobreescribe en cada ciclo
- Contiene el nombre del proximo agente (`"new_user_agent"`, `"FINISH"`, etc.)
- Es leido por la arista condicional para decidir a donde ir

#### `action_tape` -- Registro de acciones del navegador

```python
action_tape: Annotated[List[Dict], _bounded_tape_reducer]
```

- **Reducer custom** (`_bounded_tape_reducer`):

```python
def _bounded_tape_reducer(old, new):
    combined = (old or []) + (new or [])
    return combined[-50:]  # Solo las 50 mas recientes
```

- **Por que limitar a 50?** El Action Tape completo se persiste en disco como JSONL. En el estado solo mantenemos las mas recientes para que el contexto del LLM no se desborde. Esto es un **patron de ventana deslizante**.

#### `step_count` -- Prevencion de bucles infinitos

```python
step_count: Annotated[int, lambda _old, new: new]
```

- **Reducer lambda:** Siempre retorna el nuevo valor (sobreescribe)
- El Supervisor lo incrementa en cada ciclo
- Cuando excede `max_steps`, se resetea el agente al inicio de la aplicacion

#### `bugs_found` y `explored_paths` -- Tracking

```python
bugs_found: Annotated[List[str], operator.add]
explored_paths: Annotated[List[str], operator.add]
```

- Ambos usan `operator.add` para acumular datos de todas las iteraciones. Cada nodo devuelve solo el **delta** (lo que encontro en este turno) y el reducer lo concatena
- Alimentan el contexto del Supervisor para evitar redundancia y guiar la exploracion

> **Documentacion oficial sobre estado y reducers:** [docs.langchain.com/oss/python/langgraph/graph-api](https://docs.langchain.com/oss/python/langgraph/graph-api)

---

## 7. Herramientas (Tools) y el Decorador @tool

### Teoria: Que es una Tool en LangChain?

Una **Tool** (herramienta) es una funcion que un LLM puede "decidir llamar" durante su razonamiento. El flujo es:

1. Le describes la herramienta al LLM (nombre + descripcion + parametros)
2. El LLM razona y decide: "necesito llamar a la herramienta X con estos argumentos"
3. El framework ejecuta la herramienta y devuelve el resultado al LLM
4. El LLM incorpora el resultado en su razonamiento

Este ciclo se conoce como **ReAct** (Reasoning + Acting).

### Formas de definir herramientas

#### 1. Decorador `@tool` (la mas comun)

```python
from langchain_core.tools import tool

@tool
async def mi_herramienta(parametro: str) -> str:
    """Descripcion que el LLM leera para decidir si usar esta herramienta.

    Args:
        parametro: Explicacion del parametro.
    """
    resultado = await hacer_algo(parametro)
    return resultado
```

**Puntos clave:**
- El **docstring** es crucial: el LLM lo lee para decidir cuando usar la herramienta
- Los **type hints** definen el esquema de entrada automaticamente
- El **nombre** de la funcion es el nombre de la herramienta

#### 2. `StructuredTool.from_function()` (mas control)

```python
from langchain_core.tools import StructuredTool

mi_tool = StructuredTool.from_function(
    func=mi_funcion,
    name="nombre_custom",
    description="Descripcion custom",
    args_schema=MiPydanticModel,
)
```

> **Documentacion oficial sobre herramientas:** [docs.langchain.com/oss/python/langchain/tools](https://docs.langchain.com/oss/python/langchain/tools)

### Herramientas en este proyecto

El proyecto define varias herramientas especializadas, todas como fabricas (factory functions) que capturan recursos del entorno (como la `page` de Playwright):

#### Herramientas del navegador (engine.py)

| Herramienta | Archivo | Descripcion |
|---|---|---|
| `execute_browser_command` | engine.py | Ejecuta UNA accion JSON en el navegador |
| `get_dom_snapshot` | engine.py | Lee el DOM actual (solo lectura) |
| `generate_reproduction_spec` | engine.py | Genera un .spec.ts desde el Action Tape |

#### Herramientas de captura (custom_tools.py)

| Herramienta | Descripcion |
|---|---|
| `capture_bug_screenshot` | Captura screenshot cuando se detecta un bug |
| `analyze_visual_state` | Envia screenshot a LLM con vision para validacion |

#### Herramientas de memoria (memory.py + Langmem)

| Herramienta | Origen | Descripcion |
|---|---|---|
| `recall_past_findings` | memory.py (custom) | Busqueda semantica (o keyword) de bugs, sesiones y quirks |
| `record_observation` | Langmem `create_manage_memory_tool` | Registra observaciones proactivas para futuras sesiones |

### Ejemplo detallado: `execute_browser_command`

Esta es la herramienta mas importante del proyecto. Veamos como esta construida:

```python
# engine.py
def get_browser_command_tool(page: Page):
    """Factory: captura la referencia a la pagina de Playwright."""

    @tool
    async def execute_browser_command(command_json: str, config: RunnableConfig) -> str:
        """Execute ONE browser action described as strict JSON...

        Argument `command_json` MUST be a JSON object string, for example:
            {"action": "navigate", "url": "https://example.com/app"}
            {"action": "click", "selector": "[data-test-subj='submitButton']"}
        """
        # 1. Obtener thread_id del config (para el Action Tape)
        thread_id = config.get("configurable", {}).get("thread_id", "default")

        # 2. Parsear el JSON del agente
        parsed = json.loads(command_json)
        action = parsed["action"]
        params = {k: v for k, v in parsed.items() if k != "action"}

        # 3. Validar selector (rechaza XPath y selectores fragiles)
        selector_error = _validate_selector(params.get("selector", ""))
        if selector_error:
            return f"STATUS: ERROR\nERROR: {selector_error}"

        # 4. Ejecutar la accion con Playwright
        resultado = await _dispatch(page, action, params)

        # 5. Capturar snapshot del DOM despues de la accion
        snap = await extract_dom_snapshot(page)

        # 6. Registrar en el Action Tape (inmutable)
        _append_tape(thread_id, result.to_tape_entry())

        # 7. Devolver resultado formateado al agente
        return f"STATUS: OK\nRESULT: {resultado}\nDOM_SNAPSHOT:\n{snapshot_formateado}"

    return execute_browser_command
```

**Patron Factory:** La funcion `get_browser_command_tool(page)` es una **fabrica** que retorna la herramienta con la `page` de Playwright "capturada" en el closure. Esto permite que la herramienta acceda a la pagina sin que sea un parametro del agente.

**RunnableConfig:** El parametro `config: RunnableConfig` es inyectado automaticamente por LangGraph. Contiene metadatos como el `thread_id` de la mision actual. Esto permite que la herramienta escriba en el Action Tape correcto.

---

## 8. El Motor de Navegador: Record-and-Translate

### Teoria: Separacion Cerebro / Manos

El proyecto implementa un patron arquitectonico llamado **Record-and-Translate** (Grabar y Traducir), que separa dos responsabilidades:

```
+--------------------+    JSON intent    +-------------------+
|    CEREBRO (IA)    | ----------------> |   MANOS (Engine)  |
| Agentes LangGraph  |                  |   Playwright       |
| Deciden QUE hacer   |                  |   Ejecuta HOW      |
+--------------------+                  +-------------------+
                                                |
                                         Registra todo en
                                                |
                                                v
                                        +-------------------+
                                        |   Action Tape     |
                                        |   (JSONL inmutable)|
                                        +-------------------+
                                                |
                                         Se traduce a
                                                v
                                        +-------------------+
                                        |   .spec.ts        |
                                        |   (Playwright)    |
                                        +-------------------+
```

**Por que esta separacion?**

1. **Determinismo:** Las acciones del navegador son deterministas y reproducibles
2. **Depurabilidad:** El Action Tape es un log inmutable de todo lo que se hizo
3. **Reproducibilidad:** El tape se traduce a un script Playwright ejecutable
4. **Seguridad:** Los agentes no tienen acceso directo a Playwright -- solo pueden emitir intenciones JSON validadas

### Acciones Soportadas

El motor solo acepta un conjunto fijo de acciones (engine.py):

```python
ALLOWED_ACTIONS = {
    "navigate",       # {"action": "navigate", "url": "https://..."}
    "click",          # {"action": "click", "selector": "[data-test-subj='btn']"}
    "fill",           # {"action": "fill", "selector": "input#name", "value": "Oscar"}
    "press",          # {"action": "press", "selector": "input", "key": "Enter"}
    "select_option",  # {"action": "select_option", "selector": "select", "value": "opt1"}
    "hover",          # {"action": "hover", "selector": ".menu-trigger"}
    "wait_for",       # {"action": "wait_for", "selector": ".content", "state": "visible"}
    "scroll",         # {"action": "scroll", "selector": ".panel"}  o {"y": 400}
    "extract_text",   # {"action": "extract_text", "selector": "h1"}
    "snapshot",       # {"action": "snapshot"}  -- solo lee el DOM
    "check_page_health",  # Detecta banners de error y spinners
}
```

### Politica de Selectores Resilientes

Uno de los patrones mas importantes del proyecto es la **validacion de selectores** (engine.py):

```python
# Selectores RECHAZADOS (fragiles, dependen de la posicion en el DOM):
_BRITTLE_SELECTOR_PATTERNS = re.compile(r"""
    (^/)                     # XPath: /html/body/div[1]
    | (/{2})                 # XPath descendiente: //div[@class='x']
    | (:nth-child\s*\()      # CSS posicional: li:nth-child(3)
    | (:nth-of-type\s*\()    # CSS posicional: div:nth-of-type(2)
    | (:nth-last-(?:child|of-type)\s*\()  # contando desde el final
    | (:(?:first|last|only)-(?:child|of-type)\b)  # li:first-child, p:last-of-type, ...
""", re.IGNORECASE)

# Selectores PREFERIDOS (resilientes, sobreviven refactorizacion del DOM):
# 1. data-test-subj -> [data-test-subj='myButton']
# 2. aria-label     -> [aria-label='Search bar']
# 3. Texto visible  -> button:has-text('Save')
# 4. Rol semantico  -> role=button[name='Submit']
```

**Por que?** Los selectores como `div:nth-child(3)` o `//div[1]/span[2]` se rompen cuando alguien agrega un `<div>` antes. Los selectores basados en atributos semanticos (`data-test-subj`, `aria-label`) son estables.

### Extraccion del DOM (Snapshot)

Para que el agente "vea" la pagina, el motor extrae un resumen compacto con un **recorrido del DOM podado en JavaScript** (`extract_dom_snapshot` en engine.py). Omite `<script>`, `<style>`, el interior de `<svg>` y los elementos invisibles, y conserva los elementos interactivos (botones, enlaces, inputs, selects, summaries), cualquier cosa con atributo `data-test-subj` y el texto visible corto. Extrae hasta 150 elementos y el agente recibe los 80 primeros (ver *Lo que vio el agente*), una linea por cada uno:

```
* [4] <button> role=None sel='html > body > div.toolbar > button:nth-of-type(1)' label='save'
* [5] <button> role=None sel='html > body > div.toolbar > button.icon-btn:nth-of-type(2)' label='' NO_ACCESSIBLE_NAME
- [3] <div> role=None sel='html > body > div.toolbar' label='Save ×'
```

`*` marca los elementos interactivos. El `sel=` que se muestra es solo orientativo: los selectores posicionales como `:nth-of-type` se rechazan si el agente intenta usarlos. `NO_ACCESSIBLE_NAME` se describe en *Elementos sin nombre accesible*.

> **Por que no el arbol de accesibilidad?** Versiones anteriores probaban primero el arbol de accesibilidad de Playwright y caian a este recorrido. Esa via llamaba a `page.accessibility.snapshot()`, una API que no existe en la serie `playwright~=1.58` fijada, asi que nunca podia ejecutarse y todos los resumenes ya eran el recorrido del DOM. Se elimino en vez de documentarla como primaria. Portarla a `locator.aria_snapshot()` quitaria los selectores del resumen, lo que cambia lo que ve el agente, y no se hizo.

### Action Tape: Registro Inmutable

Cada accion ejecutada se registra en dos lugares:

1. **En memoria:** `_ACTION_TAPES[thread_id]` (diccionario en RAM)
2. **En disco:** `report_{thread_id}/action_tape.jsonl` (un JSON por linea)

```python
def _append_tape(thread_id: str, entry: Dict[str, Any]) -> None:
    get_action_tape(thread_id).append(entry)
    with open(_tape_path(thread_id), "a") as f:
        f.write(json.dumps(entry) + "\n")
```

Cada entrada contiene:
```json
{
    "ts": 1716000000.123,
    "action": "click",
    "params": {"selector": "[data-test-subj='saveBtn']"},
    "ok": true,
    "duration_ms": 142,
    "result": "clicked [data-test-subj='saveBtn']",
    "error": null,
    "page_url": "https://app.example.com/settings",
    "page_title": "Settings",
    "snapshot_ref": "snapshots/step_0007.txt"
}
```

**Los secretos escritos se redactan.** Un `fill` en un campo de contrasena, token, OTP o API key (reconocido por su selector, o porque el elemento es `type=password`) se registra como `"value": "<redacted>"` con `"redacted": true`. El navegador sigue recibiendo el valor real; la cinta, la salida de la herramienta, el spec generado y `traces.log` solo ven el marcador. En el spec esos pasos leen `process.env.REPLAY_SECRET_1`, `REPLAY_SECRET_2`, ... (por orden de aparicion) y la cabecera lo indica. El checkpoint de LangGraph (`agent_memory.sqlite`) conserva la conversacion del propio agente, asi que no pongas secretos reales en los prompts de las misiones.

### Generacion de .spec.ts

El Action Tape se traduce a un script ejecutable de Playwright (`generate_playwright_spec` en `engine.py`). La cabecera lleva la procedencia de la grabacion, primero corre una **comprobacion de preparacion** y los pasos grabados empiezan tras el marcador `BUG STEPS`:

```typescript
/**
 * Auto-generated reproduction for bug: Cart total ignores discount
 * Mission thread_id: realrun_cart
 *
 * Provenance:
 *   App revision: v1.4.2
 *   Session recorded: 2026-11-25T18:22:25+00:00
 *   auth.json sha256: 44136fa3...caaff8a (modified 2026-11-25T09:00:00+00:00)
 *   Preconditions (starting data):
 *     - logged in as standard_user with an empty cart
 * ...
 */
import { test, expect } from '@playwright/test';

test.use({ storageState: 'auth.json', actionTimeout: 5000, navigationTimeout: 15000 });

test('reproduce: Cart total ignores discount', async ({ page }) => {
  test.setTimeout(120_000);
  // --- SETUP CHECK (a failure here is NOT the bug) ---
  ...                       // lanza SETUP_FAILURE si la URL base no carga
                            // o aterriza en un login que la grabacion nunca visito
  // --- BUG STEPS ---
  await page.goto('https://app.example.com/cart');
  const _t = await page.locator('[data-test="total"]').first().innerText();
  expect(_t).toContain('$96.00');   // el valor esperado, cuando el agente lo reporto
});
```

El spec usa los mismos timeouts por accion (5 s) y de navegacion (15 s) que el contexto del navegador de la grabacion (`ACTION_TIMEOUT_MS` / `NAVIGATION_TIMEOUT_MS` en `engine.py`, compartidos con `main.py`), asi que un paso que fallo rapido al grabar tambien falla rapido al reproducir, con el mensaje propio de Playwright `waiting for locator(...)`, en vez de esperar al timeout de 120 s del test. Un spec que no afirma ningun sintoma (sin valor `expected`, o sin nada leido con `extract_text`) lleva un `WARNING` en la cabecera y una anotacion `warning` en el informe de Playwright: que pase **no** significa que el bug este arreglado.

Las acciones que fallaron al grabar se incluyen como **comentarios** para documentar el bug. Sin valor `expected`, el paso `extract_text` conserva la comprobacion debil de "hay texto" y el valor observado queda como comentario.

### Procedencia de la cinta: `tape_meta.json`

La cinta registra *que paso*; no registraba *donde paso*. Un spec que falla antes de llegar al bug (sesion caducada, falta un dato) se veia igual que el bug. Al empezar cada mision se escribe **una sola vez** `report_<thread_id>/tape_meta.json` (una mision reanudada conserva la cabecera de su primera ejecucion):

```json
{
  "type": "header",
  "thread_id": "realrun_cart",
  "app_name": "Swag Labs (Sauce Demo)",
  "app_url": "https://www.saucedemo.com/",
  "app_revision": "v1.4.2",
  "started_at": "2026-11-25T18:22:25+00:00",
  "tool_version": "0.2.0",
  "auth_state": {"path": "auth.json", "sha256": "44136f...", "modified": "2026-11-25T09:00:00+00:00"},
  "seed": ["logged in as standard_user with an empty cart"]
}
```

* Es un **fichero hermano**, no una primera linea de `action_tape.jsonl`: todos los lectores de la cinta siguen viendo solo acciones y las cintas antiguas no necesitan migracion.
* `app_revision` sale de `--app-revision`, luego de la variable `APP_REVISION`, luego de `app.revision` en `config.yaml`. Si no se da ninguna es `null`: nunca se adivina.
* `auth.json` solo se **huella** (SHA-256 y fecha de modificacion); su contenido, cookies incluidas, nunca se guarda.
* `seed` es `app.seed` de `config.yaml`: precondiciones en texto libre que se copian a la cabecera y al spec. Documenta; no ejecuta nada.

### Leer un spec que falla: SETUP_FAILURE o reproduccion

```mermaid
flowchart TD
    R[Ejecutar el spec generado] --> S{Que error sale?}
    S -- SETUP_FAILURE --> A[No es el bug: la sesion o los datos iniciales difieren de la grabacion]
    A --> B[Renovar auth.json con agent-auth, revisar las precondiciones de la cabecera y repetir]
    S -- cualquier otro error --> C[Los BUG STEPS se ejecutaron: esto es la reproduccion]
    S -- pasa --> D[No se reprodujo: comparar la revision de la app y los datos de la cabecera]
```

Limites que conviene conocer: la comprobacion de redireccion reconoce paginas de login por su ruta (`/login`, `/signin`, `/sso`, `/auth`), asi que una app cuyo login vive en `/` no se detecta. El habito recomendado es **ejecutar el spec una vez en una sesion limpia antes de reportar un bug**; el framework no lo hace por ti.

### Reejecutar una cinta sin modelo

`agent-explorer --replay <thread_id>` reejecuta `report_<thread_id>/action_tape.jsonl` en un contexto de navegador limpio (con `auth.json` si existe) y compara cada paso con lo grabado. No necesita LLM, ni credenciales, ni node: el `_dispatch` del motor solo necesita una pagina de Playwright. Convierte "reproducible" en una propiedad medida y puede servir de puerta en CI mediante su codigo de salida.

```mermaid
flowchart TD
    T[report_thread/action_tape.jsonl] --> E{Hay algo que comparar?}
    E -- no --> I[INCONCLUSIVE, exit 4]
    E -- si --> X[Reejecutar cada paso en un navegador limpio]
    X --> L{Aterriza en un login que la grabacion nunca visito?}
    L -- si --> S[SETUP_FAILURE, exit 2]
    L -- no --> C{Mismo resultado que lo grabado?}
    C -- si, hasta el final --> R[REPRODUCED, exit 0]
    C -- no, en el paso del sintoma --> N[NOT_REPRODUCED, exit 1]
    C -- no, antes del sintoma --> D[DIVERGED, exit 3]
```

* Un *paso sintoma* es uno que fallo al grabar, o el ultimo `extract_text` (el valor del que trata el bug). La ejecucion se detiene en el primer paso que difiere, porque lo que sigue se ejecutaria sobre un estado distinto.
* Los valores redactados de la cinta se leen de `REPLAY_SECRET_1`, `REPLAY_SECRET_2`, ... igual que en el spec generado; si falta alguno el veredicto es `INCONCLUSIVE` y no se toca el navegador.
* El resultado tambien se escribe en `report_<thread_id>/replay.json` (veredicto, motivo y una linea por paso; nunca valores secretos).
* **Efectos secundarios:** reejecutar ejecuta las acciones grabadas contra la app real, asi que puede crear datos igual que la mision. Nunca se lanza solo.
* Tras un `fill` el motor vuelve a leer el campo y registra `"effect": {"value_matches": true|false}` en la entrada de la cinta (nunca el valor). Si el campo no conservo lo escrito, se avisa al agente (`EFFECT: ...`), que es el caso del texto escrito en el elemento equivocado o reescrito por la pagina.

### Una sesion caducada detiene la mision

Si se cargo `auth.json` y la sesion guardada caduca, la app redirige a una pagina de login. Sin una comprobacion el agente exploraria el formulario como si fuera la aplicacion y lo reportaria como bug. `tools/browser/session.py` examina el resultado de cada comando y responde `STATUS: AUTH_REQUIRED` cuando:

* la pagina aterrizo en una ruta de login (`/login`, `/signin`, `/sso`, `/auth`), o
* muestra un campo de contrasena justo despues de cambiar de pagina, en una ruta que no trata de contrasenas ni cuentas (`/settings`, `/profile`, `/register`, ...), lo que cubre apps cuyo login vive en `/`.

No salta si no se cargo ninguna sesion, si el agente navego a una URL de login a proposito, o si ya escribio una contrasena el mismo (esta haciendo login). Al detectarlo, la entrada de la cinta recibe `"auth_required": true`, se le dice al agente que termine su turno con `<bugs_found>[]</bugs_found>` y la ejecucion se detiene con el mismo mecanismo que Ctrl-C: el paso en curso termina, se guarda el checkpoint y el proceso sale con codigo 130. Ejecuta `agent-auth` y despues el mismo comando; la mision se reanuda con su cinta. `tape_meta.json` conserva la huella de la primera ejecucion en `auth_state` y anade cada `auth.json` posterior y distinto a `auth_history` (solo hash y fecha de modificacion). No hay reautenticacion en vivo dentro de una mision en marcha ni automatizacion de 2FA: `agent-auth` espera 15 s al selector posterior al login.

### Elementos sin nombre accesible

Un boton de solo icono (sin texto, sin `aria-label`, sin `title` y sin test id) no se puede apuntar con un selector estable, y un lector de pantalla lo anuncia solo como "boton". Por eso el resumen que recibe el agente marca con `NO_ACCESSIBLE_NAME` cada elemento interactivo sin nombre accesible (calculado en la pagina con las reglas habituales: `aria-label`, `aria-labelledby`, un `<label>` asociado, `title`, `alt`, `value`, `placeholder` o texto visible) y empieza con una linea que los cuenta:

```
A11Y: 2 interactive element(s) have no accessible name (marked NO_ACCESSIBLE_NAME below)
* [5] <button> role=None sel='div.toolbar > button.icon-btn:nth-of-type(2)' label='' NO_ACCESSIBLE_NAME
```

El prompt del agente dice que un elemento asi es un defecto de accesibilidad en si mismo: no hay que saltarselo, ni buscar como hacerle clic, y hay que reportarlo en `<bugs_found>` con `observed` (que es y donde esta) y `expected` (un texto, `aria-label` o `title`). La marca la calcula la pagina, no el modelo; reportarla sigue siendo decision del modelo.

El mismo prompt separa un fallo de selector de un bug de la app, y el motor lo respalda: cuando un selector `has-text()` / `text=` agota el tiempo y el resumen lista un elemento *etiquetado* con ese texto (su etiqueta viene de `aria-label` o de un atributo, no de texto visible), el error lleva una linea `HINT:` que sugiere `[aria-label='...']`. Sin ella, un modelo tiende a reportar su propio selector como bug. La politica de selectores tambien rechaza `:first-child`, `:last-child`, `:first-of-type`, `:last-of-type`, `:only-*` y `:nth-last-*`, que eligen por posicion igual que `:nth-child`.

### Lo que vio el agente: instantaneas por paso

Tras cada comando el motor muestra al agente una instantanea compacta del DOM / arbol de accesibilidad. Ese texto exacto se guarda en `report_<thread_id>/snapshots/step_NNNN.txt` y la entrada de la cinta solo lleva `"snapshot_ref": "snapshots/step_0003.txt"`, asi `action_tape.jsonl` no crece. Cada instantanea se limita a 12.000 caracteres y solo se conservan las ultimas `AGENT_SNAPSHOT_KEEP` (200 por defecto); `AGENT_SNAPSHOT_KEEP=0` desactiva la funcion. Una referencia a un paso podado apunta a un fichero que ya no existe.

El resumen tiene tope: el agente ve como mucho 80 de los hasta 150 elementos que extrae el motor. Un selector elegido para un elemento por encima de ese tope, o adivinado tras un fallo, es uno que el modelo nunca vio, y un spec generado lo reproduciria como cualquier otro. Por eso cada paso con selector registra `"in_digest": true|false` y `"digest": {"shown": 80, "total": 143}`, decidido contra el resumen que el agente tenia de verdad al elegir el selector (el que devolvio el comando anterior o `get_dom_snapshot`, guardado en `tools/browser/digest.py`). La comprobacion es una coincidencia de texto de las partes especificas del selector (valores de atributo, ids, clases, textos), asi que una palabra muy comun puede dar `true`; un selector sin nada especifico (`button`) no registra nada, y actuar antes de que se mostrara ningun resumen registra `false`. Un paso con `in_digest: false` recibe en el spec generado el comentario `// NOTE: this selector was NOT in the digest the agent was shown (80 of 143 elements)`, y `test_report.md` los cuenta bajo el Action Tape.

### Evidencia del bug y veredicto "uncertain"

El bloque final `<bugs_found>` admite cuatro campos de evidencia opcionales junto a `title`, `summary`, `location` y `severity` (los bloques antiguos sin ellos siguen siendo validos):

| Campo | Significado |
|---|---|
| `observed` | El valor exacto que vio el agente |
| `observed_at` | Donde se leyo: selector o texto de la region, y URL |
| `expected` | Lo que deberia haber sido |
| `confidence` | `confirmed` (por defecto) o `uncertain` |

```json
<bugs_found>[
  {"title": "Cart total ignores discount", "summary": "Total shows the undiscounted price after SAVE20",
   "location": "/cart", "severity": "major", "observed": "$120.00",
   "observed_at": "[data-test=\"total\"] on /cart", "expected": "$96.00", "confidence": "confirmed"},
  {"title": "Coupon may reject lowercase codes", "summary": "save20 seemed to do nothing",
   "location": "/cart", "severity": "minor", "observed": "no change after save20", "confidence": "uncertain"}
]</bugs_found>
```

* **`uncertain` es una respuesta honesta**, y el prompt la pide siempre que el agente no pueda distinguir un bug de un comportamiento intencionado. Cualquier valor de `confidence` distinto de `confirmed` se trata como `uncertain`: el parser nunca redondea hacia arriba.
* **Diseno del estado:** `bugs_found` sigue siendo una lista de cadenas `"title: summary"` con **solo hallazgos confirmados**, asi que los recuentos, la memoria y el panel conservan su significado. Lo que no se pudo confirmar vive en `uncertain_findings` y la evidencia en `bug_evidence`, ambos campos `operator.add` que se asocian a un bug con la misma clave normalizada que deduplica bugs (`orchestration/findings.py`).
* **Un defecto, una entrada:** el agente suele nombrar el bug de una forma en `capture_bug_screenshot` / `generate_reproduction_spec` y de otra en el bloque final. Cuando el `observed` de la llamada al spec (y el `expected`, si existen los dos) coincide con el de una entrada del bloque, ignorando espacios, la entrada de la captura se descarta en vez de contar el defecto dos veces; si no, el bug de la captura se conserva y toma como evidencia el `observed` / `expected` que dio a la herramienta del spec.
* **Informe:** `test_report.md` lista cada bug confirmado con *Observed / Expected / Where* (o `no observed value recorded`) y una seccion aparte **Not determined**. Estas secciones las genera codigo, no el LLM.
* **Panel:** la pestana Bugs muestra la misma evidencia y lista aparte los hallazgos inciertos, nunca en el contador de bugs.
* **Memoria:** la evidencia se guarda en la entrada del catalogo de bugs y enriquece las misiones de regresion ("vi X; esperaba Y"). La huella del bug la ignora, asi que el mismo bug se sigue reconociendo con o sin evidencia. Los hallazgos inciertos no se catalogan.
* **Spec:** `generate_reproduction_spec` acepta `observed` y `expected` opcionales; ver arriba.

---

## 9. Los Modelos de Lenguaje (LLM): Proveedores Multiples

### Teoria: Chat Models en LangChain

LangChain abstrae diferentes proveedores de LLM bajo una interfaz comun. Los mas relevantes para este proyecto:

#### ChatAnthropic (Claude)

```python
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(
    model="claude-sonnet-4-6",
    temperature=0,
    api_key="sk-..."
)
```

> **Documentacion oficial:** [docs.langchain.com/oss/python/integrations/chat/anthropic](https://docs.langchain.com/oss/python/integrations/chat/anthropic)

#### ChatGoogleGenerativeAI (Gemini)

```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0,
)
```

> **Documentacion oficial:** [reference.langchain.com/python/integrations/langchain_google_genai/ChatGoogleGenerativeAI](https://reference.langchain.com/python/integrations/langchain_google_genai/ChatGoogleGenerativeAI/)

### En este proyecto: Fabrica Multi-Proveedor (llm.py)

El modulo `llm.py` implementa una **fabrica** que detecta automaticamente que proveedor usar basandose en las credenciales disponibles:

```python
def _detect_provider() -> str:
    """Orden de prioridad para auto-deteccion:"""
    # 1. Variable de entorno explicita
    if os.getenv("LLM_PROVIDER") in ("gemini", "claude"):
        return env_provider

    # 2. API Key de Anthropic -> Claude directo
    if os.getenv("ANTHROPIC_API_KEY"):
        return "claude"

    # 3. Configuracion de Vertex AI en ~/.claude/settings.json
    if _claude_vertex_config() is not None:
        return "claude"

    # 4. API Key de Google -> Gemini
    if os.getenv("GOOGLE_API_KEY"):
        return "gemini"

    # 5. Credenciales OAuth de Gemini
    if Path("~/.gemini/oauth_creds.json").is_file():
        return "gemini"

    raise RuntimeError("No LLM credentials found.")
```

### Seleccion de Modelo

El proyecto selecciona modelos diferentes segun el metodo de autenticacion:

| Proveedor | Metodo Auth | Modelo por Defecto | Razon |
|---|---|---|---|
| Claude | API Key directa | `claude-haiku-4-5` | Economico para desarrollo |
| Claude | Vertex AI (GCP) | `claude-haiku-4-5` | Economico para desarrollo |
| Gemini | API Key | `gemini-3.1-flash-lite` | Economico, rapido |
| Gemini | OAuth | `gemini-3.1-flash-lite` | Economico, rapido |

### Structured Output: Como el LLM responde con JSON

El Supervisor necesita que el LLM responda con un JSON exacto (`{"next": "agent_name"}`). LangChain lo logra con `with_structured_output()`:

```python
routing_llm = llm.with_structured_output(
    schema={
        "properties": {
            "next": {"type": "string", "enum": ["new_user_agent", "FINISH"]}
        }
    },
    method="function_calling"
)

# El LLM SOLO puede responder con:
# {"next": "new_user_agent"}  o  {"next": "FINISH"}
```

Internamente, esto usa **function calling** del LLM -- una capacidad nativa de modelos como Claude y Gemini donde el modelo genera llamadas a funciones con esquemas estrictos.

---

## 10. Persistencia: Checkpoints y Store

### Teoria: Dos tipos de memoria en LangGraph

LangGraph distingue dos tipos de persistencia:

#### 1. Checkpointer: Memoria a corto plazo (por hilo)

Guarda **snapshots automaticos** del estado del grafo en cada paso. Permite:

- **Reanudar:** Si la ejecucion falla, puede continuar desde el ultimo checkpoint
- **Time travel:** Volver a un paso anterior del grafo
- **Human-in-the-loop:** Pausar la ejecucion para aprobacion humana

```python
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

checkpointer = AsyncSqliteSaver.from_conn_string("checkpoints.db")
graph = workflow.compile(checkpointer=checkpointer)
```

Cada ejecucion se identifica por un `thread_id` unico. Dos ejecuciones con el mismo `thread_id` comparten el mismo historial de checkpoints.

> **Documentacion oficial:** [docs.langchain.com/oss/python/langgraph/persistence](https://docs.langchain.com/oss/python/langgraph/persistence)

#### 2. Store: Memoria a largo plazo (entre hilos)

Un **almacen key-value** organizado por namespaces. Persiste informacion que debe sobrevivir entre diferentes ejecuciones (diferentes `thread_id`s).

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
graph = workflow.compile(checkpointer=checkpointer, store=store)
```

Dentro de un nodo, se accede al store asi:

```python
async def mi_nodo(state, *, store=None):
    # Escribir
    await store.aput(
        namespace=("app", "abc123", "pages"),
        key="home",
        value={"url": "/", "visit_count": 5}
    )

    # Leer
    item = await store.aget(("app", "abc123", "pages"), "home")
    print(item.value)  # {"url": "/", "visit_count": 5}

    # Buscar
    results = await store.asearch(("app", "abc123", "pages"), limit=10)
```

### En este proyecto

El proyecto usa **ambos** mecanismos:

```python
# main.py (simplificado): ambos comparten el mismo fichero SQLite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.sqlite import AsyncSqliteStore

async with AsyncSqliteSaver.from_conn_string("agent_memory.sqlite") as checkpointer:
    async with AsyncSqliteStore.from_conn_string("agent_memory.sqlite") as store:
        graph = await build_graph(
            ...,
            tier="standard",
            checkpointer=checkpointer,
            store=store,
        )
```

| Mecanismo | Tablas en `agent_memory.sqlite` | Que guarda | Ciclo de vida |
|---|---|---|---|
| Checkpointer | `checkpoints`, `writes` | Estado del grafo en cada paso | Por mision (thread_id) |
| Store | `store`, `store_vectors` | Conocimiento aprendido (y sus embeddings) | Permanente (entre sesiones) |

---

## 11. El Sistema de Memoria de 4 Niveles

### Teoria: Memoria Cognitiva en Agentes

Este proyecto implementa un sistema de memoria inspirado en la psicologia cognitiva humana, con cuatro niveles. Las operaciones basadas en LLM (reflexion procedural, observaciones de agentes) utilizan el **SDK Langmem** (`langmem`).

```
+------------------------------------------------------------------+
|                    MEMORIA DEL SISTEMA                            |
|                 (LangGraph Store + Langmem SDK)                   |
|                                                                   |
|  +--------------------+  +--------------------+                   |
|  |  MEMORIA SEMANTICA |  |  MEMORIA EPISODICA |                  |
|  |  (hechos)          |  |  (experiencias)    |                   |
|  |                    |  |                    |                   |
|  |  - Paginas         |  |  - Sesiones        |                  |
|  |  - Selectores      |  |  - Catalogo bugs   |                  |
|  |  - Quirks          |  |                    |                   |
|  |  - Observaciones * |  |                    |                   |
|  +--------------------+  +--------------------+                   |
|                                                                   |
|  +--------------------+  +--------------------+                   |
|  |  MEMORIA PROCEDU.  |  |  PRIORIZACION      |                  |
|  |  (habilidades)     |  |  (que testear)     |                   |
|  |                    |  |                    |                   |
|  |  - Prompt optim. * |  |  - Paginas riesgo  |                  |
|  |  - Reglas routing  |  |  - Bugs recurrentes|                  |
|  |  - Que evitar      |  |                    |                   |
|  +--------------------+  +--------------------+                   |
+------------------------------------------------------------------+
  * = Powered by Langmem SDK
```

### Organizacion por Namespaces

Toda la memoria se organiza en el Store con namespaces jerarquicos (module docstring of `memory.py`):

```
("app", "{url_hash}", "pages")               # Semantica: paginas conocidas
("app", "{url_hash}", "selectors")           # Semantica: fiabilidad de selectores
("app", "{url_hash}", "quirks")              # Semantica: comportamientos raros de la app
("app", "{url_hash}", "agent_observations")  # Semantica: observaciones de agentes (Langmem)
("episodes", "{url_hash}", "sessions")       # Episodica: resumen de sesiones
("episodes", "{url_hash}", "bugs")           # Episodica: catalogo de bugs
("procedures", "{url_hash}", "agent_prompts")   # Procedural: prompts optimizados (Langmem)
("procedures", "{url_hash}", "routing_rules")   # Procedural: reglas del supervisor
```

El `url_hash` es un hash SHA-256 de la URL de la app (`app_url_hash()`, memory.py), lo que permite que la memoria sea **por aplicacion**: si testeas dos apps diferentes, cada una tiene su propia memoria.

```mermaid
flowchart LR
    subgraph Run[Durante la mision]
        A[Agentes] -- record_observation, memorias semanticas --> ST[(Store)]
        ST -- MEMORY_CONTEXT + recall_past_findings --> A
    end
    subgraph After[Despues de la mision]
        EP[write_episode_memory + catalog_bug] --> ST
        PR[update_procedural_memory] -- prompts optimizados, reglas de routing --> ST
    end
    ST -- prioritize_pages + generate_regression_missions --> NEXT[Siguiente sesion]
    Run --> After
```

### Nivel 1: Memoria Semantica (Hechos)

La memoria semantica almacena **conocimiento factual** sobre la aplicacion bajo test.

#### Paginas conocidas (`update_page_knowledge`, memory.py)

Cada vez que un agente navega exitosamente a una pagina:

```python
await update_page_knowledge(store, url_hash, page_url="https://app.com/settings", page_title="Settings")
```

Se registra:
```json
{
    "url": "/settings",
    "visit_count": 3,
    "title": "Settings",
    "last_seen": "2026-05-17T10:30:00Z"
}
```

**Para que?** El Supervisor sabe que paginas ya se exploraron y puede dirigir agentes a areas no visitadas.

#### Fiabilidad de selectores (`track_selector`, memory.py)

Cada selector usado se rastrea con su tasa de exito/fallo:

```python
await track_selector(store, url_hash, selector="[data-test-subj='saveBtn']", success=True)
await track_selector(store, url_hash, selector=".old-class-name", success=False)
```

**Para que?** Los selectores con alta tasa de fallo indican areas fragiles de la UI.

#### Quirks de la aplicacion (`record_quirk`, memory.py)

Comportamientos inesperados descubiertos durante el testing:

```python
await record_quirk(
    store, url_hash,
    description="La pagina de settings tarda 8 segundos en cargar despues de guardar",
    page="/settings",
    category="performance",
    discovered_by="impatient_user_agent"
)
```

### Nivel 2: Memoria Episodica (Experiencias)

La memoria episodica almacena **que paso en cada sesion de testing**.

#### Resumenes de sesiones (`write_session_summary`, memory.py)

Al finalizar cada mision:

```python
await write_session_summary(
    store, url_hash,
    thread_id="test_login_01",
    mission_prompt="Test the login flow...",
    action_tape=[...],           # Todas las acciones ejecutadas
    bugs_found=["Error on submit"],
    explored_paths=["/login", "/dashboard"],
)
```

Se registra:
```json
{
    "thread_id": "test_login_01",
    "total_actions": 25,
    "successful_actions": 22,
    "bugs_found": 1,
    "pages_covered": ["/login", "/dashboard"],
    "outcome": "bugs_found",
    "completed_at": "2026-05-17T11:00:00Z"
}
```

#### Catalogo de bugs (`catalog_bug`, memory.py)

Los bugs se deduplicican usando un fingerprint determinista:

```python
def _bug_fingerprint(summary, page):
    normalized = f"{page}:{summary[:100]}".strip().lower()
    return hashlib.md5(normalized.encode()).hexdigest()[:12]
```

Si el mismo bug aparece en multiples sesiones, se incrementa el `seen_count` en lugar de duplicar la entrada.

### Nivel 3: Memoria Procedural (Habilidades)

La memoria procedural almacena **que funciono y que no** para mejorar las futuras sesiones.

#### Reflexion post-batch (`update_procedural_memory`, memory.py — powered by Langmem)

Despues de ejecutar todas las misiones de un batch, el sistema usa el **prompt optimizer de Langmem** (`create_prompt_optimizer(kind="prompt_memory")`) para reflexionar sobre los resultados. El optimizer recibe los resumenes de sesiones como trayectorias y genera prompts optimizados para cada agente y para las reglas de routing del supervisor.

```python
# memory_backends.py -- el unico modulo que importa langmem (de forma diferida)
class LangmemOptimizer:
    def __init__(self, llm):
        import langmem
        self._optimizer = langmem.create_prompt_optimizer(llm, kind="prompt_memory")

    async def optimize(self, prompt, trajectory, *, context):
        result = await self._optimizer.ainvoke({
            "trajectories": [(list(trajectory), {"context": context})],
            "prompt": prompt,
        })
        return result if isinstance(result, str) else str(result)

# memory.py -- update_procedural_memory acepta cualquier PromptOptimizer
optimized = await optimizer.optimize(base_prompt, trajectory_messages, context="batch review")
```

Cada mision se atribuye a la persona que nombra su `thread_id` (`persona_for_thread_id`). Las sesiones se guardan bajo el thread id pero los agentes leen su suplemento por nombre de persona, asi que aprender bajo el thread id nunca se leeria despues. Las misiones cuyos ids no siguen ninguna convencion de persona (p. ej. `smoke_checkout_01`) alimentan solo las reglas de routing. Si falla la optimizacion de un prompt, se registra y se cuenta, y las demas personas siguen aprendiendo.

El optimizer analiza los resultados y genera prompts mejorados que se inyectan en los agentes en la siguiente ejecucion:

```
LEARNED FROM PAST SESSIONS:
Key observations:
- The settings page uses a custom save mechanism with 5s debounce
- Error banners appear inside a shadow DOM container

Effective strategies:
- Testing with very long strings (>1000 chars) reliably triggers validation bugs
- Rapid form submission exposes race conditions

Avoid:
- Testing navigation menu items — they are fully static and bug-free
```

#### Suplementos de prompt por agente (`get_agent_prompt_supplement`, memory.py)

Cada agente recibe un suplemento personalizado basado en lo aprendido:

```python
supplement = await get_agent_prompt_supplement(store, url_hash, "adversarial_user_agent")
if supplement:
    focus = f"{focus}\n\n{supplement}"
```

Esto hace que los agentes sean **mas inteligentes con el tiempo**: no repiten errores de sesiones pasadas.

### Nivel 4: Priorizacion (Que testear primero)

El sistema calcula un **score de riesgo** para cada pagina (`prioritize_pages()` in `memory.py`):

```python
async def prioritize_pages(store, url_hash) -> str:
    page_scores = {}

    # Paginas con mas bugs -> mayor riesgo
    for bug in bugs:
        page_scores[page] += bug.seen_count * 2

    # Paginas con quirks confirmados -> mayor riesgo
    for quirk in quirks:
        page_scores[page] += quirk.confirmed_count

    # Selectores con fallos -> area fragil
    for selector in selectors:
        page_scores[page] += selector.failure_count * 1.5
```

Resultado inyectado al Supervisor:
```
HIGH_RISK_PAGES (prioritize testing these areas):
- /settings (risk score: 12)
- /user/profile (risk score: 8)
- /reports/export (risk score: 5)
```

### Herramientas de Consulta y Observacion

#### `recall_past_findings` (busqueda semantica)

Los agentes pueden consultar la memoria a largo plazo durante su ejecucion. Cuando el store tiene un indice de embeddings configurado, la busqueda usa **similitud vectorial semantica**; si no, hace fallback a busqueda por palabras clave:

```python
@tool
async def recall_past_findings(query: str) -> str:
    """Recall bugs, quirks, and session history related to a query."""
    # Busca semanticamente en bugs, sesiones y quirks
    bugs = await store.asearch(namespace, query=query, limit=8)
    ...
```

Un agente puede invocar:
```json
{"name": "recall_past_findings", "args": {"query": "login page validation"}}
```

Y recibir:
```
KNOWN BUGS (2):
  - Save button returns 500 on concurrent requests (seen 3x, status: open)
  - Date picker overlaps with footer on mobile (seen 1x, status: open)

PAST SESSIONS (1):
  - test_settings_01: 15 actions, 2 bugs, outcome=bugs_found

KNOWN QUIRKS (1):
  - Settings page uses debounced save with 5s delay (confirmed 2x)
```

#### `record_observation` (Langmem `create_manage_memory_tool`)

Los agentes pueden registrar proactivamente observaciones de alto nivel que el procesamiento estructurado del Action Tape no captura:

```json
{"name": "record_observation", "args": {"content": "The settings page has an unusual 5-second debounce on save that causes confusion"}}
```

Estas observaciones se almacenan en el namespace `("app", url_hash, "agent_observations")` y aparecen en la seccion `AGENT_OBSERVATIONS` del `MEMORY_CONTEXT` del supervisor en ejecuciones futuras.

---

## 12. Integraciones Externas: MCP y Skills

### MCP: Model Context Protocol

#### Que es MCP?

El **Model Context Protocol** (MCP) es un protocolo abierto (donado a la Linux Foundation en diciembre 2025) que permite a los LLMs interactuar con herramientas externas de forma estandarizada. Fue creado originalmente por Anthropic.

**Analogia:** MCP es como un "USB para herramientas de IA" -- cualquier herramienta que implemente el protocolo puede conectarse a cualquier agente que lo soporte.

#### langchain-mcp-adapters

Este proyecto usa `langchain-mcp-adapters` para convertir herramientas MCP en herramientas LangChain:

```python
# custom_tools.py (simplificado)
from langchain_mcp_adapters.client import MultiServerMCPClient

async def get_mcp_tools(config_path: str) -> list:
    """Carga herramientas MCP desde la configuracion."""

    # 1. Leer configuracion de servidores MCP
    with open(config_path) as f:
        config = json.load(f)

    # 2. Conectar a todos los servidores
    async with MultiServerMCPClient(config["mcpServers"]) as client:
        tools = client.get_tools()

    return tools
```

#### Configuracion (mcp_servers.json)

```json
{
    "mcpServers": {
        "github": {
            "transport": "http",
            "url": "https://api.githubcopilot.com/mcp/"
        },
        "example-docs": {
            "transport": "http",
            "url": "https://example.com/docs/_mcp/"
        }
    }
}
```

Cada servidor MCP expone herramientas especificas. Por ejemplo, el servidor de GitHub expone:
- `get_pull_request` -- obtener datos de un PR
- `get_pull_request_files` -- archivos modificados
- `get_pull_request_diff` -- diff del PR

> **Documentacion oficial:** [github.com/langchain-ai/langchain-mcp-adapters](https://github.com/langchain-ai/langchain-mcp-adapters)

### Skills: Scripts Externos

El proyecto tambien soporta "skills" -- scripts externos que los agentes pueden ejecutar:

```python
# Buscar informacion de un skill
resultado = fetch_agent_skill("mi_skill")
# Retorna: SKILL.md + lista de scripts disponibles

# Ejecutar un script
resultado = run_agent_skill_script("mi_skill", "verificar_datos.py", args=["--check"])
# Ejecuta en subprocess con timeout de 60s
```

Los skills siguen un modelo de **progressive disclosure**: primero se muestra la documentacion (`SKILL.md`), luego los scripts disponibles, y solo se ejecutan cuando el agente los necesita.

---

## 13. Las Misiones: Formato YAML y Enrutamiento

### Formato de Mision

Una mision es un archivo YAML que describe que testear en lenguaje natural:

```yaml
# missions/new_user_agent.yaml
missions:
  - thread_id: "test_onboarding_01"
    graph: standard
    prompt: >
      You are testing the application for the first time.
      Navigate to the login page, explore the main dashboard,
      and document any confusing UX patterns you find.
      Focus on discoverability of features.

  - thread_id: "test_onboarding_02"
    graph: standard
    prompt: >
      Test the signup flow as a completely new user.
      Try creating an account with various input combinations.
```

### Enrutamiento: Standard vs. Advanced

Una mision indica su grafo con el campo `graph:`, que resuelve `resolve_tier()` en `orchestration/personas.py` antes de arrancar ningun navegador (un valor invalido falla enseguida):

```yaml
- thread_id: "test_accessibility_forms"
  graph: advanced        # o: standard
  prompt: >
    ...
```

Sin `graph:`, el nivel se deduce del `thread_id`. Ese mecanismo esta **obsoleto** y muestra un aviso:

```python
# orchestration/personas.py -- derivado de las palabras clave de las personas avanzadas
ADVANCED_KEYWORDS = (
    "accessibility", "a11y",
    "data_heavy", "data-heavy",
    "impatient",
    "returning",
    "explorer", "chaos", "autonomous",
)

# Si el thread_id contiene alguna de estas palabras (subcadena simple) -> grafo avanzado
# Si no -> grafo estandar (3 personas)
```

Como es una coincidencia de subcadena simple, un id como `test_new_user_explorer_notes` se ejecutaria en el grafo avanzado. Define `graph:` de forma explicita para evitar sorpresas. Las misiones generadas desde un PR siempre llevan `graph:`.

Ejemplos:
- `graph: standard` -> **Grafo estandar** (3 agentes)
- `graph: advanced` -> **Grafo avanzado** (4 personas + explorador)
- sin `graph:`, `thread_id: "chaos_navigation_stress"` -> **Grafo avanzado** (deduccion obsoleta, con aviso)

### Misiones de Regresion

El sistema puede generar misiones automaticamente desde el catalogo de bugs (`generate_regression_missions()` in `memory.py`):

```python
async def generate_regression_missions(store, url_hash):
    bugs = await store.asearch(("episodes", url_hash, "bugs"), limit=30)
    open_bugs = [b for b in bugs if b.value["status"] == "open"]

    missions = []
    for page, bug_summaries in pages_with_bugs.items():
        missions.append({
            "thread_id": f"regression_01_{page}",
            "prompt": f"Regression test for page '{page}'. "
                      f"Previously discovered bugs: {bug_summaries}. "
                      "Verify whether these bugs still exist."
        })
    return missions
```

Se activa con `--regression`:
```bash
agent-explorer --regression --headed
```

---

## 14. Generacion de Tests desde Pull Requests

### Flujo PR -> Misiones

El sistema puede analizar un Pull Request de GitHub y generar misiones de testing automaticamente:

```bash
agent-explorer --pr-url https://github.com/org/repo/pull/123 --execute
```

El flujo es:

```
   PR URL
     |
     v
  fetch_pr_data()         # MCP (GitHub) o `gh` CLI
     |
     v
  {title, body,           # Metadatos del PR
   files, diff}
     |
     v
  generate_missions_from_pr()   # LLM analiza y genera
     |
     v
  [Mission YAML]          # Misiones listas para ejecutar
     |
     v
  run_missions()          # Ejecucion normal del grafo
```

### Doble estrategia de obtencion de datos

El `pr_analyzer.py` intenta primero con MCP y luego cae a `gh` CLI:

```python
async def fetch_pr_data(pr_url, mcp_config_path):
    # 1. Intentar con MCP (GitHub server)
    try:
        return await _fetch_pr_data_mcp(owner, repo, pr_number, mcp_config)
    except Exception:
        pass

    # 2. Fallback: gh CLI
    return await _fetch_pr_data_gh(owner, repo, pr_number)
```

### Control de presupuesto de contexto

Los diffs de PRs pueden ser enormes. El sistema aplica presupuestos estrictos:

| Parametro | Default | Variable de Entorno |
|---|---|---|
| Diff maximo | 40 KB | `PR_PROMPT_DIFF_BUDGET_CHARS` |
| Body maximo | 8 KB | `PR_PROMPT_BODY_BUDGET_CHARS` |
| Lista de archivos | 80 files | `PR_PROMPT_FILE_LIST_LIMIT` |
| Prompt de mision | 1.2 KB | `PR_GENERATED_MISSION_PROMPT_MAX_CHARS` |

Cuando el diff excede el presupuesto, se aplica un algoritmo de "presupuesto por archivo" que distribuye el espacio entre los archivos modificados:

```python
def _build_diff_excerpt(diff_text, budget):
    """Smarter diff trimming:
    - Diffs pequenos: se incluyen completos
    - Diffs grandes: se asigna un presupuesto por archivo
    - Siempre se preservan los headers de archivo y las lineas cambiadas
    """
```

---

## 15. Flujo de Ejecucion Completo

### Diagrama secuencial paso a paso

```
1. INICIO
   |
   v
2. CLI parsea argumentos (--missions, --headed, --provider, etc.)
   |
   v
3. Carga config.yaml + .env (interpolacion de variables de entorno)
   |
   v
4. Auto-detecta proveedor LLM (Claude o Gemini)
   |
   v
5. Inicializa Playwright (browser, contexto, pagina)
   |
   v
6. Inicializa persistencia (un unico fichero SQLite, agent_memory.sqlite):
   |-- AsyncSqliteSaver (checkpoints)
   |-- AsyncSqliteStore (memoria a largo plazo)
   |
   v
7. Carga herramientas:
   |-- MCP tools (mcp_servers.json)
   |-- Agent Skills (agent-skills/)
   |
   v
7b. Construye ambos grafos una vez: build_graph(tier="standard") y build_graph(tier="advanced"):
   |-- Crear agentes con prompts personalizados (desde el registro de personas)
   |-- Cargar suplementos de memoria procedural
   |-- Compilar StateGraph con checkpointer + store, timeouts de nodo y manejo de fallos
   |
   v
8. Para cada mision en el YAML (un Ctrl-C detiene en un punto seguro; relanza para reanudar):
   |
   |  8a. Elegir el grafo segun el campo `graph:` de la mision
   |      |
   |  8b. Ejecutar con astream(version="v2"):
   |      |
   |      |  CICLO DEL GRAFO:
   |      |  +--> SUPERVISOR
   |      |  |    - Lee mision + progreso + bugs + memoria
   |      |  |    - Elige siguiente agente (o FINISH)
   |      |  |    - Controla limite de pasos
   |      |  |
   |      |  +--> AGENTE SELECCIONADO
   |      |  |    - Razona (AIMessage)
   |      |  |    - Llama herramientas (ToolMessage)
   |      |  |      - execute_browser_command -> JSON -> Playwright
   |      |  |      - get_dom_snapshot -> lee la pagina
   |      |  |      - capture_bug_screenshot -> evidencia visual
   |      |  |      - generate_reproduction_spec -> .spec.ts
   |      |  |      - recall_past_findings -> consulta memoria
   |      |  |    - Escribe memorias semanticas desde Action Tape
   |      |  |
   |      |  +--> SUMMARIZER
   |      |       - Si hay muchos mensajes, comprime los viejos
   |      |       - Mantiene: primer HumanMessage + 20 recientes
   |      |       - Reemplaza el medio con UN HumanMessage resumen,
   |      |         colocado justo despues del prompt de la mision
   |      |
   |      |  (REPITE hasta FINISH o error)
   |      |  Un agente sin actividad durante node_idle_timeout_s se cancela y se
   |      |  reintenta; si sigue fallando, el supervisor recibe un mensaje [NODE FAILED].
   |      |
   |  8c. Generar reporte (LLM resume el transcript)
   |      |
   |  8d. Escribir memoria episodica (un fallo se registra y se cuenta, nunca es silencioso):
   |      |-- Session summary
   |      |-- Bug catalog (deduplicado)
   |
   v
9. Post-batch:
   |-- Reflexion procedural (LLM analiza todas las sesiones)
   |-- Actualizar suplementos de agentes y reglas de routing
   |
   v
10. Artefactos generados por mision:
    report_{thread_id}/
    |-- traces.log              # Transcript completo (se amplia, con una marca, al reanudar)
    |-- test_report.md          # Reporte ejecutivo generado por LLM
    |-- tape_meta.json          # Procedencia: revision de la app, sesion, huella de auth.json, seed
    |-- action_tape.jsonl       # Log inmutable de acciones (las entradas pueden llevar snapshot_ref)
    |-- snapshots/              # Lo que vio el agente en cada paso (acotado)
    |-- reproduction_*.spec.ts  # Scripts Playwright reproducibles
    |-- screenshots/            # Evidencia visual de bugs
```

### Manejo de errores transitorios

Los errores transitorios de la API (503, 429 / limites de uso, cuota, 529 "overloaded") se reintentan con **backoff** mediante `with_retry()` en `runtime/retry.py`. Envuelve tanto el stream completo de la mision como la generacion del reporte:

```python
async def with_retry(fn, *, max_attempts=5, base_delay=2, ...):
    for attempt in range(max_attempts):
        try:
            return await fn()
        except Exception as exc:
            if not is_transient_error(exc):
                raise                                # un fallo real: no se reintenta
            if attempt >= max_attempts - 1:
                raise                                # sin mas intentos
            # 2s, 4s, 8s... ; un limite de uso espera 30s + 15s * intento (+ jitter)
            await asyncio.sleep(retry_delay(attempt, exc, base_delay))
```

Un stream de mision reintentado **se reanuda desde el checkpoint** (`initial_state=None`) en lugar de empezar de cero.

### Timeouts de nodo, fallos y parada limpia

Otras tres capas rodean al grafo (`orchestration/resilience.py`, `runtime/drain.py`):

1. **Timeout por inactividad.** Cada agente y el supervisor se registran con `timeout=TimeoutPolicy(idle_timeout=...)` (`config.yaml` > `runtime.node_idle_timeout_s`, 300 s por defecto). Cualquier llamada al LLM o a una herramienta que empiece o termine dentro del nodo renueva el temporizador, asi que un turno largo pero sano nunca se corta; solo se cancela un navegador o una peticion colgados. Un nodo que agoto el tiempo se reintenta `node_retries` veces.
2. **Manejo de fallos.** Un agente que sigue fallando se convierte en un mensaje `[NODE FAILED]` y el control vuelve al supervisor (pasando por el Summarizer), que puede elegir otro enfoque. Los errores transitorios de la API se **relanzan** a proposito, para que sigan aplicando las esperas largas de `with_retry`.
3. **Parada limpia.** El primer Ctrl-C (o SIGTERM) llama a `RunControl.request_drain()`: el paso en curso termina, se guarda el checkpoint, se lanza `GraphDrained` y el proceso sale con estado 130. Ejecutar el mismo comando otra vez reanuda la mision sin repetir el paso ya terminado. Un segundo Ctrl-C aborta al instante.

```mermaid
flowchart TD
    N[Se ejecuta un nodo agente o Supervisor] --> T{Inactivo mas de node_idle_timeout_s?}
    T -- no --> OK[Actualizacion devuelta, checkpoint guardado]
    T -- si --> R{Quedan reintentos? node_retries}
    R -- si --> N
    R -- no --> E{Error transitorio de la API?}
    E -- si --> W[Se relanza: with_retry espera con backoff]
    E -- no --> F[Mensaje NODE FAILED]
    F --> S[Summarizer] --> SV[El Supervisor elige otro enfoque]
```

```mermaid
stateDiagram-v2
    [*] --> Running: agent-explorer --missions ...
    Running --> Running: un nodo termina, checkpoint guardado
    Running --> Draining: 1er Ctrl-C / SIGTERM (request_drain)
    Draining --> Stopped: paso actual terminado, checkpoint guardado, exit 130
    Stopped --> Running: mismo comando otra vez (mismo thread_id) reanuda
    Draining --> Aborted: 2o Ctrl-C
    Running --> Reporting: el Supervisor responde FINISH
    Reporting --> [*]: se escriben test_report.md y la memoria episodica
```

---

## 16. Patrones Arquitectonicos Clave

### 1. Record-and-Translate

**Problema:** Los agentes de IA son no-deterministas. Si un agente interactua directamente con el navegador, no puedes reproducir un bug.

**Solucion:** Separar la **intencion** (JSON) de la **ejecucion** (Playwright). Todo se graba en un tape inmutable que luego se traduce a codigo ejecutable.

### 2. Supervisor con Structured Output

**Problema:** Un LLM que decide "a donde ir" en texto libre puede generar nombres de agentes inexistentes o ambiguos.

**Solucion:** Usar `with_structured_output(schema)` para forzar al LLM a responder con un JSON valido contra un enum de valores permitidos.

### 3. Bounded State con Reducers Custom

**Problema:** En un grafo ciclico, los mensajes y datos se acumulan indefinidamente, agotando el contexto del LLM.

**Solucion:** Usar reducers custom que limitan el tamano del estado:
- `_bounded_tape_reducer`: Maximo 50 entradas en el Action Tape
- `make_summarizer_node`: Comprime mensajes antiguos manteniendo el primero + 20 recientes

### 4. Fabrica de Herramientas con Closure

**Problema:** Las herramientas del agente necesitan acceso a recursos (la `page` de Playwright, el `store` de memoria) que no son parametros del agente.

**Solucion:** Funciones fabrica que capturan recursos via closure:

```python
def get_browser_command_tool(page: Page):  # page capturada en closure
    @tool
    async def execute_browser_command(command_json: str, config: RunnableConfig) -> str:
        await page.click(...)  # page disponible aqui
    return execute_browser_command
```

### 5. Selector Resilience Guard

**Problema:** Los selectores CSS fragiles (basados en posicion) se rompen con cualquier cambio en el DOM.

**Solucion:** Validacion en tiempo de ejecucion que rechaza selectores posicionales y guia al agente hacia alternativas estables.

### 6. Memoria Cognitiva Multi-Nivel

**Problema:** Los agentes no aprenden de sesiones pasadas.

**Solucion:** Cuatro niveles de memoria (semantica, episodica, procedural, priorizacion) que informan tanto a los agentes (via prompt supplements) como al supervisor (via routing context).

### 7. Context Budget Management

**Problema:** Los LLMs tienen ventana de contexto limitada. Enviar todo el historial, todos los diffs, y toda la memoria puede exceder el limite.

**Solucion:** Presupuestos estrictos en cada punto:
- Transcript del reporte: 35KB maximo (head + tail)
- Diff de PRs: 40KB con distribucion por archivo
- Mensajes del supervisor: compactados a una linea por mensaje
- Memoria: limitada a las N entradas mas relevantes

### 8. Memoria "best-effort" que nunca es silenciosa

**Problema:** Un almacen de memoria roto no debe abortar una mision, pero tragarse el error (`except Exception: pass`) permitia que una mision corriera una hora sin aprender nada y que nadie lo supiera.

**Solucion:** Toda operacion de memoria que pueda fallar pasa por `guarded()` (`memory_health.py`): mantiene la mision en marcha, registra el traceback en el logger `agentic_explorer.memory`, cuenta el fallo y avisa por consola una vez por tipo. El reporte de la mision muestra un contador `Memory errors`.

### 9. Dependencias reemplazables detras de adaptadores

**Problema:** `langmem` no publica version desde oct. 2025 y al importarlo arrastra un import de LangGraph que LangGraph 2.0 elimina.

**Solucion:** Solo `memory_backends.py` lo importa, de forma diferida, detras de un protocolo `PromptOptimizer` pequeno y una fabrica de la herramienta de observaciones. Reemplazarlo es un cambio en un unico fichero, y la logica de memoria se prueba con un optimizador falso.

---

## 17. Glosario

| Termino | Definicion |
|---|---|
| **StateGraph** | Grafo de estados de LangGraph que define el flujo de trabajo |
| **Node (Nodo)** | Funcion que transforma el estado del grafo |
| **Edge (Arista)** | Conexion entre nodos que define el flujo de ejecucion |
| **Conditional Edge** | Arista cuyo destino depende del estado actual |
| **Reducer** | Funcion que define como se combinan actualizaciones de un campo del estado |
| **Checkpointer** | Backend que persiste snapshots del estado para reanudar ejecuciones |
| **Store** | Almacen key-value para memoria a largo plazo entre hilos |
| **Supervisor** | Nodo central que decide que agente actua siguiente |
| **Swarm** | Patron multi-agente con enrutamiento dinamico |
| **Action Tape** | Log inmutable de todas las acciones del navegador (JSONL) |
| **Record-and-Translate** | Patron que separa intencion (JSON) de ejecucion (Playwright) |
| **MCP** | Model Context Protocol -- protocolo para herramientas externas |
| **Tool** | Funcion que un LLM puede decidir llamar durante su razonamiento |
| **Structured Output** | Forzar al LLM a responder con JSON validado contra un esquema |
| **ReAct** | Reasoning + Acting -- ciclo de razonamiento y accion del agente |
| **Thread ID** | Identificador unico de una ejecucion/mision del grafo |
| **Namespace** | Ruta jerarquica para organizar datos en el Store |
| **DOM Snapshot** | Representacion compacta del estado visual de la pagina web |
| **Accessibility Tree** | Representacion del DOM orientada a lectores de pantalla |

---

## 18. Referencias y Documentacion Oficial

### LangGraph

| Recurso | URL |
|---|---|
| Documentacion principal | [docs.langchain.com/oss/python/langgraph/graph-api](https://docs.langchain.com/oss/python/langgraph/graph-api) |
| Referencia StateGraph | [reference.langchain.com/python/langgraph/graph/state/StateGraph](https://reference.langchain.com/python/langgraph/graph/state/StateGraph) |
| Persistencia (Checkpoints + Store) | [docs.langchain.com/oss/python/langgraph/persistence](https://docs.langchain.com/oss/python/langgraph/persistence) |
| AsyncSqliteSaver | [reference.langchain.com/python/langgraph.checkpoint.sqlite/aio/AsyncSqliteSaver](https://reference.langchain.com/python/langgraph.checkpoint.sqlite/aio/AsyncSqliteSaver) |
| Subgraphs | [docs.langchain.com/oss/python/langgraph/use-subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs) |
| Human-in-the-loop | [docs.langchain.com/oss/python/langchain/human-in-the-loop](https://docs.langchain.com/oss/python/langchain/human-in-the-loop) |

### Patrones Multi-Agente

| Recurso | URL |
|---|---|
| langgraph-supervisor (PyPI) | [pypi.org/project/langgraph-supervisor](https://pypi.org/project/langgraph-supervisor/) |
| langgraph-supervisor (GitHub) | [github.com/langchain-ai/langgraph-supervisor-py](https://github.com/langchain-ai/langgraph-supervisor-py) |
| langgraph-swarm (PyPI) | [pypi.org/project/langgraph-swarm](https://pypi.org/project/langgraph-swarm/) |
| langgraph-swarm (GitHub) | [github.com/langchain-ai/langgraph-swarm-py](https://github.com/langchain-ai/langgraph-swarm-py) |

### LangChain

| Recurso | URL |
|---|---|
| Herramientas (Tools) | [docs.langchain.com/oss/python/langchain/tools](https://docs.langchain.com/oss/python/langchain/tools) |
| ChatAnthropic (Claude) | [docs.langchain.com/oss/python/integrations/chat/anthropic](https://docs.langchain.com/oss/python/integrations/chat/anthropic) |
| ChatGoogleGenerativeAI (Gemini) | [reference.langchain.com/python/integrations/langchain_google_genai/ChatGoogleGenerativeAI](https://reference.langchain.com/python/integrations/langchain_google_genai/ChatGoogleGenerativeAI/) |

### Integraciones

| Recurso | URL |
|---|---|
| langchain-mcp-adapters | [github.com/langchain-ai/langchain-mcp-adapters](https://github.com/langchain-ai/langchain-mcp-adapters) |
| MCP (Agentic AI Foundation) | [docs.langchain.com/oss/python/langchain/mcp](https://docs.langchain.com/oss/python/langchain/mcp) |

### Playwright

| Recurso | URL |
|---|---|
| Documentacion Python | [playwright.dev/python](https://playwright.dev/python/) |
| API Reference | [playwright.dev/python/docs/api/class-playwright](https://playwright.dev/python/docs/api/class-playwright) |
| Guia de la libreria | [playwright.dev/python/docs/library](https://playwright.dev/python/docs/library) |

### Proveedores de LLM

| Recurso | URL |
|---|---|
| Anthropic (Claude) API | [docs.anthropic.com](https://docs.anthropic.com) |
| Google AI (Gemini) | [ai.google.dev](https://ai.google.dev) |

---

> **Nota:** Este documento fue generado como material didactico y refleja el estado del proyecto y las APIs a fecha de mayo 2026. Las APIs de LangGraph y LangChain evolucionan rapidamente; consulta siempre la documentacion oficial para verificar la informacion mas actualizada.
