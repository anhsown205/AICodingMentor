import * as fs from 'fs';
import * as path from 'path';
import * as vscode from 'vscode';

export interface LlmEnvUpdateInput {
  provider: string;
  baseUrl: string;
  model: string;
  apiKey?: string | null;
  allowRemote?: boolean;
  extensionPath?: string;
}

/**
 * Updates or appends KEY=VALUE pairs inside a .env file string while preserving
 * comments and all unrelated keys (such as MODULE3_INTERNAL_TOKEN).
 */
export function upsertEnvContent(
  existingContent: string,
  updates: Record<string, string>
): string {
  const lines = existingContent ? existingContent.split(/\r?\n/) : [];
  const handled = new Set<string>();
  const output: string[] = [];

  for (const line of lines) {
    const match = line.match(/^([A-Za-z_][A-Za-z0-9_]*)=/);
    if (match && Object.prototype.hasOwnProperty.call(updates, match[1])) {
      const key = match[1];
      output.push(`${key}=${updates[key]}`);
      handled.add(key);
    } else {
      output.push(line);
    }
  }

  for (const [key, value] of Object.entries(updates)) {
    if (!handled.has(key)) {
      output.push(`${key}=${value}`);
    }
  }

  return `${output.join('\n').replace(/\n+$/, '')}\n`;
}

function findProjectRootDir(extensionPath?: string): string | null {
  const candidates: string[] = [];
  if (extensionPath) {
    candidates.push(extensionPath, path.dirname(extensionPath));
  }
  for (const folder of vscode.workspace.workspaceFolders ?? []) {
    const fsPath = folder.uri.fsPath;
    candidates.push(fsPath, path.dirname(fsPath));
  }
  const activePath = vscode.window.activeTextEditor?.document.uri.fsPath;
  if (activePath) {
    let dir = path.dirname(activePath);
    for (let i = 0; i < 4; i++) {
      candidates.push(dir);
      dir = path.dirname(dir);
    }
  }

  for (const dir of candidates) {
    if (!dir) {
      continue;
    }
    const hasCompose = fs.existsSync(path.join(dir, 'docker-compose.yml'));
    const hasModule3 = fs.existsSync(path.join(dir, 'moudle-3'));
    if (hasCompose && hasModule3) {
      return dir;
    }
  }
  return vscode.workspace.workspaceFolders?.[0]?.uri.fsPath ?? null;
}

/**
 * Saves LLM configuration to root `.env` (for Docker Compose) and `moudle-3/.env`
 * (for local .venv runs) when found. Returns the list of updated file paths.
 */
export function saveLlmConfigToEnvFiles(input: LlmEnvUpdateInput): string[] {
  const rootDir = findProjectRootDir(input.extensionPath);
  if (!rootDir) {
    return [];
  }

  const normalizedProvider = input.provider.trim().toLowerCase() === 'ollama'
    ? 'ollama'
    : 'openai_compatible';

  const updates: Record<string, string> = {
    LLM_PROVIDER: normalizedProvider,
  };
  if (normalizedProvider === 'ollama') {
    updates.OLLAMA_BASE_URL = input.baseUrl.trim();
    updates.OLLAMA_MODEL = input.model.trim();
    updates.ALLOW_REMOTE_OLLAMA = input.allowRemote ? 'true' : 'false';
    updates.LLM_BASE_URL = '';
    updates.LLM_MODEL = '';
  } else {
    updates.LLM_BASE_URL = input.baseUrl.trim();
    updates.LLM_MODEL = input.model.trim();
  }
  if (typeof input.apiKey === 'string' && input.apiKey.trim().length > 0) {
    updates.LLM_API_KEY = input.apiKey.trim();
  }

  const targetFiles = [path.join(rootDir, '.env')];
  const module3Dir = path.join(rootDir, 'moudle-3');
  if (fs.existsSync(module3Dir)) {
    targetFiles.push(path.join(module3Dir, '.env'));
  }

  const savedPaths: string[] = [];
  for (const filePath of targetFiles) {
    try {
      const existing = fs.existsSync(filePath)
        ? fs.readFileSync(filePath, 'utf8')
        : '';
      const nextContent = upsertEnvContent(existing, updates);
      fs.writeFileSync(filePath, nextContent, 'utf8');
      savedPaths.push(filePath);
    } catch {
      // Skip unwritable paths cleanly
    }
  }
  return savedPaths;
}
