//! OpenTelemetry integration
//!
//! Provides OTLP exporter setup and configuration.

use crate::error::{Error, Result};
use opentelemetry::trace::TracerProvider;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

/// Telemetry configuration
#[derive(Debug, Clone)]
pub struct TelemetryConfig {
    /// Service name
    pub service_name: String,
    /// Service version
    pub service_version: Option<String>,
    /// OTLP endpoint
    pub otlp_endpoint: Option<String>,
    /// Environment filter (e.g., "rsagentscope=debug")
    pub env_filter: Option<String>,
    /// Enable console output
    pub console_output: bool,
}

impl TelemetryConfig {
    /// Create a new config with service name
    pub fn new(service_name: impl Into<String>) -> Self {
        Self {
            service_name: service_name.into(),
            service_version: None,
            otlp_endpoint: None,
            env_filter: None,
            console_output: true,
        }
    }

    /// Set service version
    pub fn with_version(mut self, version: impl Into<String>) -> Self {
        self.service_version = Some(version.into());
        self
    }

    /// Set OTLP endpoint
    pub fn with_otlp_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.otlp_endpoint = Some(endpoint.into());
        self
    }

    /// Set environment filter
    pub fn with_env_filter(mut self, filter: impl Into<String>) -> Self {
        self.env_filter = Some(filter.into());
        self
    }

    /// Disable console output
    pub fn without_console(mut self) -> Self {
        self.console_output = false;
        self
    }
}

/// Guard that shuts down telemetry when dropped
pub struct TelemetryGuard {
    tracer_provider: Option<SdkTracerProvider>,
}

impl Drop for TelemetryGuard {
    fn drop(&mut self) {
        if let Some(provider) = self.tracer_provider.take() {
            if let Err(e) = provider.shutdown() {
                eprintln!("Error shutting down tracer provider: {:?}", e);
            }
        }
    }
}

/// Initialize telemetry with the given configuration
pub fn init_telemetry(config: TelemetryConfig) -> Result<TelemetryGuard> {
    let env_filter = config
        .env_filter
        .map(|f| EnvFilter::try_new(f))
        .transpose()
        .map_err(|e| Error::Internal(format!("Invalid env filter: {}", e)))?
        .unwrap_or_else(|| {
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"))
        });

    let tracer_provider = if let Some(endpoint) = config.otlp_endpoint {
        // Set up OTLP exporter
        let exporter = opentelemetry_otlp::SpanExporter::builder()
            .with_tonic()
            .with_endpoint(&endpoint)
            .build()
            .map_err(|e| Error::Internal(format!("Failed to create OTLP exporter: {}", e)))?;

        let tracer_provider = SdkTracerProvider::builder()
            .with_batch_exporter(exporter)
            .build();

        // Create tracer
        let tracer = tracer_provider.tracer(config.service_name.clone());

        // Create OpenTelemetry layer
        let otel_layer = tracing_opentelemetry::layer().with_tracer(tracer);

        // Build subscriber
        if config.console_output {
            tracing_subscriber::registry()
                .with(env_filter)
                .with(tracing_subscriber::fmt::layer())
                .with(otel_layer)
                .try_init()
                .map_err(|e| Error::Internal(format!("Failed to init subscriber: {}", e)))?;
        } else {
            tracing_subscriber::registry()
                .with(env_filter)
                .with(otel_layer)
                .try_init()
                .map_err(|e| Error::Internal(format!("Failed to init subscriber: {}", e)))?;
        }

        Some(tracer_provider)
    } else {
        // No OTLP endpoint, just use console logging
        if config.console_output {
            tracing_subscriber::registry()
                .with(env_filter)
                .with(tracing_subscriber::fmt::layer())
                .try_init()
                .map_err(|e| Error::Internal(format!("Failed to init subscriber: {}", e)))?;
        } else {
            tracing_subscriber::registry()
                .with(env_filter)
                .try_init()
                .map_err(|e| Error::Internal(format!("Failed to init subscriber: {}", e)))?;
        }

        None
    };

    Ok(TelemetryGuard { tracer_provider })
}

/// Shutdown telemetry (called automatically when guard is dropped)
pub fn shutdown_telemetry(guard: TelemetryGuard) {
    drop(guard);
}
