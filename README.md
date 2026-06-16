# Bot Tienda

**Bot Tienda** es un asistente conversacional por voz y texto que automatiza la atención al cliente para tiendas de barrio y comercios locales a través de WhatsApp. Permite a los tenderos gestionar pedidos, registrar cuentas por cobrar (fiados), consultar niveles de inventario y coordinar entregas de forma automática, permitiendo a los clientes interactuar de manera natural mediante mensajes de voz.

Este producto está diseñado específicamente para pequeños comerciantes y repartidores que buscan optimizar su operación diaria sin necesidad de interfaces complejas. Al integrar tecnologías de procesamiento de lenguaje natural y síntesis de voz, **Bot Tienda** actúa como un canal de ventas inteligente que entiende la intención del cliente, procesa la transacción de negocio correspondiente y responde de manera fluida y oportuna.

## Arquitectura

El flujo conversacional y la arquitectura de **Bot Tienda** siguen el siguiente camino crítico desde que el cliente envía un mensaje hasta la respuesta del sistema:

```mermaid
flowchart TD
    Cliente[Cliente WhatsApp] -->|Envía mensaje| Meta[WhatsApp / Meta API]
    Meta -->|POST /tienda/whatsapp/webhook| Webhook[routes_whatsapp.py]
    Webhook -->|Validación HMAC| Pipeline[TiendaAudioPipeline.process]
    
    subgraph Procesamiento de Entrada
        Pipeline -->|Si es audio| STT[STT: Transcripción de Audio]
        Pipeline -->|Si es texto| DirectInput[Texto Directo]
    end

    STT --> NLU[TiendaNLU.classify]
    DirectInput --> NLU
    NLU -->|Clasifica TiendaIntent| Orchestrator[PersistingTiendaOrchestrator.process]

    subgraph Orquestador y Negocio
        Orchestrator -->|TiendaOrchestrator.route| Modules[Módulos de Negocio]
        Modules -->|Fiados| ModFiados[Módulo Fiados]
        Modules -->|Pedidos| ModPedidos[Módulo Pedidos]
        Modules -->|Inventario| ModInventario[Módulo Inventario]
        Modules -->|Entregas| ModEntregas[Módulo Entregas]
        Orchestrator -->|Persistencia de Eventos y Estado| DB[(supabase_store)]
    end

    ModFiados --> ResponseGen[Generación de Respuesta]
    ModPedidos --> ResponseGen
    ModInventario --> ResponseGen
    ModEntregas --> ResponseGen

    subgraph Procesamiento de Salida
        ResponseGen -->|Si requiere voz| TTS[TTS: Síntesis de Voz]
        ResponseGen -->|Si es texto| DirectOutput[Texto Directo]
    end

    TTS --> SendWA[WhatsApp API]
    DirectOutput --> SendWA
    SendWA -->|Respuesta al cliente| Cliente
```

## Quickstart local

Sigue estos pasos para clonar el repositorio, configurar tu entorno e inicializar la aplicación de **Bot Tienda** de forma local en modo de desarrollo:

1. `git clone https://github.com/Opobue/bot-neutro.git`
2. `cp .env.example .env`  (editar `WHATSAPP_TOKEN`, etc.)
3. `pip install -e ".[dev]"`
4. `USE_SUPABASE=0 uvicorn bot_tienda_adapter.asgi:get_app --factory --reload`
5. Abrir `http://localhost:8000/admin`

## Documentación

Para obtener información detallada sobre el funcionamiento del sistema, consulta los siguientes documentos de referencia de **Bot Tienda**:

- [API Bot Tienda](docs/API_BOT_TIENDA.md)
- [Arquitectura](docs/ARCHITECTURE.md)
