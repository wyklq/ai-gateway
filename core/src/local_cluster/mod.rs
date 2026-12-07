//! Local llama.cpp cluster support.
//!
//! Discovers models from the local instances' `GET /v1/models` endpoint and
//! load balances chat completion requests across the configured endpoints based
//! on their `GET /slots` state. Requests (including SSE responses) are passed
//! through to the chosen upstream without buffering or rewriting.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use actix_web::{web, HttpRequest, HttpResponse};
use futures::future::join_all;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{debug, warn};

use crate::handler::chat::create_chat_completion;
use crate::handler::{AvailableModels, CallbackHandlerFn};
use crate::routing::RoutingStrategy;
use crate::types::gateway::{ChatCompletionRequestWithTools, CostCalculator};
use crate::types::guardrails::service::GuardrailsEvaluator;
use crate::GatewayApiError;

/// Sentinel used when a busy slot has no finite remaining token budget.
pub const INF: u64 = (1u64 << 63) - 1;

fn default_slots_path() -> String {
    "/slots".to_string()
}

fn default_timeout_ms() -> u64 {
    100
}

fn default_retry_after_seconds() -> u64 {
    10
}

fn default_max_stale_ms() -> u64 {
    1000
}

fn default_max_request_bytes() -> usize {
    64 * 1024 * 1024
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalEndpointConfig {
    pub id: String,
    pub base_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalClusterConfig {
    pub endpoints: Vec<LocalEndpointConfig>,
    #[serde(default = "default_slots_path")]
    pub slots_path: String,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default = "default_retry_after_seconds")]
    pub retry_after_seconds: u64,
    #[serde(default = "default_max_stale_ms")]
    pub max_stale_ms: u64,
    /// Maximum accepted chat completion request body size, in bytes.
    ///
    /// The body is buffered so the `model` field can be inspected before
    /// forwarding, hence the cap. Defaults to 64 MiB to accommodate long
    /// context (256k/512k) payloads.
    #[serde(default = "default_max_request_bytes")]
    pub max_request_bytes: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalModel {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub owned_by: String,
}

#[derive(Debug, Serialize)]
pub struct LocalModelsResponse {
    pub object: String,
    pub data: Vec<LocalModel>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EndpointStats {
    pub index: usize,
    pub free: usize,
    pub total_n_remain: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Route(usize),
    TooManyRequests,
    Unavailable,
}

enum Remain {
    Finite(u64),
    Unbounded,
}

/// Parses `next_token[0].n_remain` for a slot.
fn parse_remain(slot: &Value) -> Option<Remain> {
    let mut next_token = slot.get("next_token")?;
    if let Some(array) = next_token.as_array() {
        next_token = array.first()?;
    }
    if !next_token.is_object() {
        return None;
    }
    let n_remain = next_token.get("n_remain")?.as_i64()?;
    if n_remain < 0 {
        Some(Remain::Unbounded)
    } else {
        Some(Remain::Finite(n_remain as u64))
    }
}

/// Computes `(free_slots, total_n_remain)` from a `/slots` array.
///
/// Only busy slots contribute to `total_n_remain`; idle slots may carry a stale
/// `next_token` from a previous task which must be ignored.
pub fn aggregate(slots: &[Value]) -> (usize, u64) {
    let mut free = 0usize;
    let mut total_n_remain = 0u64;
    let mut has_unbounded = false;

    for slot in slots {
        let is_processing = slot
            .get("is_processing")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if !is_processing {
            free += 1;
            continue;
        }

        match parse_remain(slot) {
            Some(Remain::Finite(remain)) => {
                total_n_remain = total_n_remain.saturating_add(remain).min(INF);
            }
            Some(Remain::Unbounded) | None => has_unbounded = true,
        }
    }

    (free, if has_unbounded { INF } else { total_n_remain })
}

/// Selects an endpoint from the healthy stats.
///
/// Layer 1: most free slots. Layer 2: smallest `total_n_remain`. Ties are
/// resolved with round-robin so equivalent endpoints are used evenly.
pub fn select_endpoint(stats: &[EndpointStats], round_robin: &AtomicUsize) -> Decision {
    if stats.is_empty() {
        return Decision::Unavailable;
    }

    let max_free = stats.iter().map(|s| s.free).max().unwrap_or(0);
    if max_free == 0 {
        return Decision::TooManyRequests;
    }

    let candidates: Vec<&EndpointStats> = stats.iter().filter(|s| s.free == max_free).collect();
    let min_remain = candidates
        .iter()
        .map(|s| s.total_n_remain)
        .min()
        .unwrap_or(INF);
    let finalists: Vec<&EndpointStats> = candidates
        .into_iter()
        .filter(|s| s.total_n_remain == min_remain)
        .collect();

    let position = round_robin.fetch_add(1, Ordering::Relaxed);
    Decision::Route(finalists[position % finalists.len()].index)
}

pub struct LocalCluster {
    config: LocalClusterConfig,
    client: reqwest::Client,
    models: Vec<LocalModel>,
    round_robin: AtomicUsize,
}

impl LocalCluster {
    /// Creates the cluster and discovers local models from every endpoint.
    pub async fn new(config: LocalClusterConfig) -> Self {
        let client = reqwest::Client::new();
        let models = Self::discover_models(&client, &config).await;
        if models.is_empty() {
            warn!(
                target: "local_cluster",
                "No local models discovered from configured endpoints"
            );
        }
        Self {
            config,
            client,
            models,
            round_robin: AtomicUsize::new(0),
        }
    }

    pub fn models(&self) -> &[LocalModel] {
        &self.models
    }

    pub fn retry_after_seconds(&self) -> u64 {
        self.config.retry_after_seconds
    }

    pub fn max_request_bytes(&self) -> usize {
        self.config.max_request_bytes
    }

    pub fn has_model(&self, model: &str) -> bool {
        let name = model.rsplit('/').next().unwrap_or(model);
        self.models.iter().any(|m| m.id == name)
    }

    async fn discover_models(
        client: &reqwest::Client,
        config: &LocalClusterConfig,
    ) -> Vec<LocalModel> {
        let requests = config.endpoints.iter().map(|endpoint| {
            let url = format!("{}/v1/models", endpoint.base_url.trim_end_matches('/'));
            let client = client.clone();
            async move {
                let response = client
                    .get(url)
                    .timeout(Duration::from_secs(2))
                    .send()
                    .await
                    .ok()?;
                if !response.status().is_success() {
                    return None;
                }
                response.json::<Value>().await.ok()
            }
        });

        let mut models = Vec::new();
        let mut seen = HashSet::new();
        for value in join_all(requests).await.into_iter().flatten() {
            for model in Self::parse_models(&value) {
                if seen.insert(model.id.clone()) {
                    models.push(model);
                }
            }
        }
        models
    }

    fn parse_models(value: &Value) -> Vec<LocalModel> {
        let mut models = Vec::new();

        if let Some(items) = value.get("data").and_then(|v| v.as_array()) {
            for item in items {
                if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                    models.push(LocalModel {
                        id: id.to_string(),
                        object: "model".to_string(),
                        created: item.get("created").and_then(|v| v.as_i64()).unwrap_or(0),
                        owned_by: item
                            .get("owned_by")
                            .and_then(|v| v.as_str())
                            .unwrap_or("llamacpp")
                            .to_string(),
                    });
                }
            }
        }

        if models.is_empty() {
            if let Some(items) = value.get("models").and_then(|v| v.as_array()) {
                for item in items {
                    let id = item
                        .get("model")
                        .and_then(|v| v.as_str())
                        .or_else(|| item.get("name").and_then(|v| v.as_str()));
                    if let Some(id) = id {
                        models.push(LocalModel {
                            id: id.to_string(),
                            object: "model".to_string(),
                            created: 0,
                            owned_by: "llamacpp".to_string(),
                        });
                    }
                }
            }
        }

        models
    }

    fn slots_url(&self, endpoint: &LocalEndpointConfig) -> String {
        let path = if self.config.slots_path.starts_with('/') {
            self.config.slots_path.clone()
        } else {
            format!("/{}", self.config.slots_path)
        };
        format!("{}{}", endpoint.base_url.trim_end_matches('/'), path)
    }

    async fn fetch_stats(&self) -> Vec<EndpointStats> {
        let timeout = Duration::from_millis(self.config.timeout_ms);
        let requests = self
            .config
            .endpoints
            .iter()
            .enumerate()
            .map(|(index, endpoint)| {
                let url = self.slots_url(endpoint);
                let client = self.client.clone();
                async move {
                    let fetched_at = Instant::now();
                    let response = client.get(url).timeout(timeout).send().await.ok()?;
                    if !response.status().is_success() {
                        debug!(
                            target: "local_cluster",
                            "Slots endpoint {} returned status {}",
                            endpoint.id,
                            response.status()
                        );
                        return None;
                    }
                    let value: Value = response.json().await.ok()?;
                    let slots = value.as_array()?;
                    if slots.is_empty() {
                        debug!(
                            target: "local_cluster",
                            "Slots endpoint {} returned an empty array",
                            endpoint.id
                        );
                        return None;
                    }
                    let (free, total_n_remain) = aggregate(slots);
                    Some((
                        EndpointStats {
                            index,
                            free,
                            total_n_remain,
                        },
                        fetched_at,
                    ))
                }
            });

        let max_stale = Duration::from_millis(self.config.max_stale_ms);
        let snapshots = join_all(requests).await;
        let now = Instant::now();
        snapshots
            .into_iter()
            .flatten()
            .filter(|(_, fetched_at)| now.duration_since(*fetched_at) <= max_stale)
            .map(|(stats, _)| stats)
            .collect()
    }

    /// Fetches the current `/slots` state of all endpoints and selects a target.
    pub async fn choose(&self) -> Decision {
        let stats = self.fetch_stats().await;
        select_endpoint(&stats, &self.round_robin)
    }

    /// Passes the request through to the selected endpoint.
    pub async fn forward(
        &self,
        request: &HttpRequest,
        body: web::Bytes,
        endpoint_index: usize,
    ) -> Result<HttpResponse, GatewayApiError> {
        let endpoint = self.config.endpoints.get(endpoint_index).ok_or_else(|| {
            GatewayApiError::CustomError(format!("Unknown endpoint index: {endpoint_index}"))
        })?;

        let mut url = format!(
            "{}{}",
            endpoint.base_url.trim_end_matches('/'),
            request.path()
        );
        if !request.query_string().is_empty() {
            url.push('?');
            url.push_str(request.query_string());
        }

        let method = reqwest::Method::from_bytes(request.method().as_str().as_bytes())
            .map_err(|e| GatewayApiError::CustomError(e.to_string()))?;

        let mut builder = self.client.request(method, url);
        for (name, value) in request.headers() {
            if is_hop_by_hop(name.as_str()) {
                continue;
            }
            if let Ok(value) = value.to_str() {
                builder = builder.header(name.as_str(), value);
            }
        }

        let upstream = builder
            .body(body)
            .send()
            .await
            .map_err(|e| GatewayApiError::CustomError(e.to_string()))?;

        let status = actix_web::http::StatusCode::from_u16(upstream.status().as_u16())
            .unwrap_or(actix_web::http::StatusCode::BAD_GATEWAY);
        let mut response = HttpResponse::build(status);
        for (name, value) in upstream.headers() {
            if is_hop_by_hop(name.as_str()) {
                continue;
            }
            if let Ok(value) = value.to_str() {
                response.insert_header((name.as_str(), value));
            }
        }

        let stream = upstream
            .bytes_stream()
            .map(|chunk| chunk.map_err(actix_web::error::ErrorBadGateway));
        Ok(response.streaming(stream))
    }
}

fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
            | "host"
            | "content-length"
    )
}

fn too_many_requests(retry_after_seconds: u64) -> HttpResponse {
    HttpResponse::TooManyRequests()
        .insert_header(("Retry-After", retry_after_seconds.to_string()))
        .json(serde_json::json!({
            "error": {
                "code": 429,
                "message": "no free slots available",
                "type": "rate_limit_error"
            }
        }))
}

fn service_unavailable() -> HttpResponse {
    HttpResponse::ServiceUnavailable()
        .insert_header(("Retry-After", "1".to_string()))
        .json(serde_json::json!({
            "error": {
                "code": 503,
                "message": "no healthy upstream endpoint",
                "type": "unavailable_error"
            }
        }))
}

/// Lists the models discovered from the local cluster.
pub async fn local_list_models(
    cluster: web::Data<Arc<LocalCluster>>,
) -> Result<HttpResponse, GatewayApiError> {
    Ok(HttpResponse::Ok().json(LocalModelsResponse {
        object: "list".to_string(),
        data: cluster.models().to_vec(),
    }))
}

/// Minimal view of a chat request, used only to read the `model` field.
///
/// Deserializing into this instead of `serde_json::Value` avoids materializing
/// the whole (potentially tens of MiB) request body as a JSON tree.
#[derive(Deserialize)]
struct ModelPeek {
    #[serde(default)]
    model: Option<String>,
}

/// Handles chat completions for locally discovered models.
///
/// Models that are not part of the local cluster fall back to the regular
/// gateway pipeline.
#[allow(clippy::too_many_arguments)]
pub async fn local_chat_completions(
    req: HttpRequest,
    cluster: web::Data<Arc<LocalCluster>>,
    callback_handler: web::Data<CallbackHandlerFn>,
    provided_models: web::Data<AvailableModels>,
    cost_calculator: web::Data<Box<dyn CostCalculator>>,
    evaluator_service: web::Data<Box<dyn GuardrailsEvaluator>>,
    body: web::Bytes,
) -> Result<HttpResponse, GatewayApiError> {
    let model = serde_json::from_slice::<ModelPeek>(&body)
        .ok()
        .and_then(|peek| peek.model);

    let Some(model) = model else {
        let request =
            serde_json::from_slice::<ChatCompletionRequestWithTools<RoutingStrategy>>(&body)?;
        return create_chat_completion(
            web::Json(request),
            callback_handler,
            req,
            provided_models,
            cost_calculator,
            evaluator_service,
        )
        .await;
    };

    if !cluster.has_model(&model) {
        let request =
            serde_json::from_slice::<ChatCompletionRequestWithTools<RoutingStrategy>>(&body)?;
        return create_chat_completion(
            web::Json(request),
            callback_handler,
            req,
            provided_models,
            cost_calculator,
            evaluator_service,
        )
        .await;
    }

    match cluster.choose().await {
        Decision::Unavailable => Ok(service_unavailable()),
        Decision::TooManyRequests => Ok(too_many_requests(cluster.retry_after_seconds())),
        Decision::Route(index) => cluster.forward(&req, body, index).await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn busy(n_remain: i64) -> Value {
        json!({
            "is_processing": true,
            "next_token": [{"n_remain": n_remain, "n_decoded": 10}]
        })
    }

    fn idle(n_remain: i64) -> Value {
        json!({
            "is_processing": false,
            "next_token": [{"n_remain": n_remain}]
        })
    }

    fn endpoint_stats(index: usize, free: usize, total_n_remain: u64) -> EndpointStats {
        EndpointStats {
            index,
            free,
            total_n_remain,
        }
    }

    #[test]
    fn prefers_more_free_slots_then_smaller_remain() {
        let stats = vec![
            endpoint_stats(0, 2, 100),
            endpoint_stats(1, 3, 800),
            endpoint_stats(2, 3, 300),
            endpoint_stats(3, 3, 300),
        ];
        let rr = AtomicUsize::new(0);
        match select_endpoint(&stats, &rr) {
            Decision::Route(index) => assert!(index == 2 || index == 3),
            other => panic!("unexpected decision: {other:?}"),
        }
    }

    #[test]
    fn round_robin_alternates_between_equal_endpoints() {
        let stats = vec![endpoint_stats(2, 3, 300), endpoint_stats(3, 3, 300)];
        let rr = AtomicUsize::new(0);
        assert_eq!(select_endpoint(&stats, &rr), Decision::Route(2));
        assert_eq!(select_endpoint(&stats, &rr), Decision::Route(3));
        assert_eq!(select_endpoint(&stats, &rr), Decision::Route(2));
    }

    #[test]
    fn all_full_returns_too_many_requests() {
        let stats = vec![endpoint_stats(0, 0, 0), endpoint_stats(1, 0, 10)];
        let rr = AtomicUsize::new(0);
        assert_eq!(select_endpoint(&stats, &rr), Decision::TooManyRequests);
    }

    #[test]
    fn empty_healthy_set_returns_unavailable() {
        let rr = AtomicUsize::new(0);
        assert_eq!(select_endpoint(&[], &rr), Decision::Unavailable);
    }

    #[test]
    fn unbounded_remain_is_infinity() {
        let slots = vec![busy(100), busy(-1)];
        let (free, total) = aggregate(&slots);
        assert_eq!(free, 0);
        assert_eq!(total, INF);
    }

    #[test]
    fn idle_slot_residual_remain_is_ignored() {
        let slots = vec![idle(0), busy(50)];
        let (free, total) = aggregate(&slots);
        assert_eq!(free, 1);
        assert_eq!(total, 50);
    }

    #[test]
    fn missing_next_token_makes_remain_unknown() {
        let slots = vec![json!({"is_processing": true})];
        let (free, total) = aggregate(&slots);
        assert_eq!(free, 0);
        assert_eq!(total, INF);

        let slots = vec![json!({"is_processing": true, "next_token": []})];
        let (_, total) = aggregate(&slots);
        assert_eq!(total, INF);
    }

    #[test]
    fn zero_remain_busy_slot_contributes_zero() {
        let slots = vec![busy(0)];
        let (free, total) = aggregate(&slots);
        assert_eq!(free, 0);
        assert_eq!(total, 0);
    }
}
