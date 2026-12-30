import * as vscode from 'vscode';
import { LlmFallbackPayload, ProviderKeySummary } from '../types/contract';

export type ProviderVaultId = 'gemini' | 'groq' | 'openrouter';

const VAULT_PROVIDERS: ReadonlyArray<{
  id: ProviderVaultId;
  baseUrl: string;
  defaultModel: string;
}> = [
  {
    id: 'gemini',
    baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai',
    defaultModel: 'gemini-3.5-flash-lite',
  },
  {
    id: 'groq',
    baseUrl: 'https://api.groq.com/openai/v1',
    defaultModel: 'qwen/qwen3.8-27b',
  },
  {
    id: 'openrouter',
    baseUrl: 'https://openrouter.ai/api/v1',
    defaultModel: 'openrouter/free',
  },
];

const SECRET_PREFIX = 'aiCodingMentor.apiKey.';

export function maskApiKey(raw: string | undefined | null): string {
  const cleaned = (raw ?? '').trim();
  if (!cleaned) {
    return '';
  }
  if (cleaned.length <= 8) {
    return '*'.repeat(cleaned.length);
  }
  return `${cleaned.slice(0, 4)}...${cleaned.slice(-4)}`;
}

export function detectProviderVaultId(provider: string, baseUrl: string): ProviderVaultId | null {
  if (provider === 'ollama') {
    return null;
  }
  const lower = (baseUrl || '').toLowerCase();
  if (lower.includes('groq.com')) {
    return 'groq';
  }
  if (lower.includes('openrouter.ai')) {
    return 'openrouter';
  }
  if (lower.includes('generativelanguage.googleapis.com') || lower.includes('google')) {
    return 'gemini';
  }
  return null;
}

/**
 * Stores per-provider API keys securely in VS Code SecretStorage so users enter
 * each provider's API key once and can switch models with a single click.
 */
export class ApiKeyVault {
  constructor(private readonly secrets?: vscode.SecretStorage) {}

  public async getKey(providerId: ProviderVaultId): Promise<string> {
    if (!this.secrets) {
      return '';
    }
    const stored = await this.secrets.get(`${SECRET_PREFIX}${providerId}`);
    return (stored ?? '').trim();
  }

  public async setKey(providerId: ProviderVaultId, apiKey: string): Promise<void> {
    if (!this.secrets) {
      return;
    }
    const cleaned = apiKey.trim();
    if (!cleaned) {
      await this.secrets.delete(`${SECRET_PREFIX}${providerId}`);
      return;
    }
    await this.secrets.store(`${SECRET_PREFIX}${providerId}`, cleaned);
  }

  public async deleteKey(providerId: ProviderVaultId): Promise<void> {
    if (!this.secrets) {
      return;
    }
    await this.secrets.delete(`${SECRET_PREFIX}${providerId}`);
  }

  public async getSummary(): Promise<Record<ProviderVaultId, ProviderKeySummary>> {
    const result = {} as Record<ProviderVaultId, ProviderKeySummary>;
    for (const item of VAULT_PROVIDERS) {
      const key = await this.getKey(item.id);
      result[item.id] = {
        has_key: key.length > 0,
        preview: maskApiKey(key),
      };
    }
    return result;
  }

  /**
   * Builds an ordered list of cross-provider fallbacks (excluding the active provider)
   * from all providers that have a saved API key, plus local Ollama as last resort.
   */
  public async buildFallbacks(activeProviderId: ProviderVaultId | 'ollama' | null): Promise<LlmFallbackPayload[]> {
    const fallbacks: LlmFallbackPayload[] = [];
    for (const item of VAULT_PROVIDERS) {
      if (item.id === activeProviderId) {
        continue;
      }
      const key = await this.getKey(item.id);
      if (!key) {
        continue;
      }
      fallbacks.push({
        provider: 'openai_compatible',
        base_url: item.baseUrl,
        model: item.defaultModel,
        api_key: key,
        allow_remote: false,
      });
    }
    if (activeProviderId !== 'ollama') {
      fallbacks.push({
        provider: 'ollama',
        base_url: 'http://host.docker.internal:11434',
        model: 'qwen2.5-coder:3b',
        api_key: null,
        allow_remote: false,
      });
    }
    return fallbacks;
  }
}
