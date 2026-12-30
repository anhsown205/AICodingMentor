import { randomBytes, randomUUID } from 'crypto';
import * as vscode from 'vscode';
import {
  isApiClientError,
  MAX_PAYLOAD_BYTES,
  MentorApiClient,
} from '../services/apiClient';
import { ApiKeyVault, detectProviderVaultId, ProviderVaultId } from '../services/apiKeyVault';
import { ContextCollector } from '../services/contextCollector';
import { SuggestedCodeContentProvider } from '../services/diffProvider';
import { saveLlmConfigToEnvFiles } from '../services/envFileWriter';
import { EditorHighlightManager } from '../services/highlightManager';
import { sanitizeTerminalLog, splitMessageAndTerminalLog } from '../services/sanitizer';
import { TerminalCaptureService } from '../services/terminalCapture';
import {
  AnalysisMode,
  AnalyzeDebugRequest,
  BackendHealthStatus,
  CapturedTerminalError,
  CodeLocation,
  ContextPreview,
  FileContext,
  LlmConfigState,
  LlmConfigUpdatePayload,
  PedagogicalLevel,
  ReferenceItem,
  RelatedCodeContext,
  ResolvedAnalysisMode,
  RootCauseAnalysis,
  SessionSummary,
  SuggestedFileFix,
  UserDocumentItem,
} from '../types/contract';

interface UserChatMessage {
  id: string;
  role: 'user';
  text: string;
  level: PedagogicalLevel;
  fileContext: FileContext;
  errorCount: number;
  timestamp: string;
}

interface AssistantChatMessage {
  id: string;
  role: 'assistant';
  level: PedagogicalLevel;
  answer: string;
  suggestedCode: string | null;
  suggestedFixes?: SuggestedFileFix[];
  references: ReferenceItem[];
  rootCauseAnalysis?: RootCauseAnalysis | null;
  analysisMode?: ResolvedAnalysisMode;
  usedUserDocs?: string[];
  fileContext?: FileContext | null;
  timestamp: string;
}

interface ErrorChatMessage {
  id: string;
  role: 'error';
  text: string;
  retryable?: boolean;
  openDocsAction?: boolean;
  timestamp: string;
}

interface InfoChatMessage {
  id: string;
  role: 'info';
  text: string;
  timestamp: string;
}

type ChatMessage =
  | UserChatMessage
  | AssistantChatMessage
  | ErrorChatMessage
  | InfoChatMessage;

interface PendingRetryPayload {
  message: string;
  selectedLevel: PedagogicalLevel;
  rawTerminalLog: string | null;
  includeTerminal: boolean;
  analysisMode: AnalysisMode;
  selectedDocumentIds: string[];
}

interface ContextSnapshot {
  userMessage: string;
  code: string;
  language: string;
  diagnostics: AnalyzeDebugRequest['diagnostics'];
  fileContext: FileContext;
  selectionRange: vscode.Range | null;
  relatedContexts?: RelatedCodeContext[];
  rawTerminalLog: string | null;
  includeTerminal: boolean;
  analysisMode: AnalysisMode;
  selectedDocumentIds: string[];
}

export interface SidebarRuntimeSettings {
  includeTerminalByDefault: boolean;
  autoCollectDiagnostics: boolean;
}

type WebviewIncomingMessage =
  | { command?: 'ready'; type?: 'ready' }
  | {
      command?: 'sendMessage';
      type?: 'sendMessage';
      message: string;
      selectedLevel: PedagogicalLevel;
      terminalLog?: string | null;
      includeTerminal?: boolean;
    }
  | { command?: 'retryLast'; type?: 'retryLast' }
  | {
      command?: 'escalateLevel';
      type?: 'escalateLevel';
      targetLevel: PedagogicalLevel;
      terminalLog?: string | null;
      includeTerminal?: boolean;
    }
  | { command?: 'cancelRequest'; type?: 'cancelRequest' }
  | { command?: 'selectLevel'; type?: 'selectLevel'; selectedLevel: PedagogicalLevel }
  | { command?: 'setIncludeTerminal'; type?: 'setIncludeTerminal'; includeTerminal: boolean }
  | { command?: 'clearHighlights'; type?: 'clearHighlights' }
  | { command?: 'jumpToLocation'; type?: 'jumpToLocation'; location: CodeLocation }
  | { command?: 'applyFileFix'; type?: 'applyFileFix'; fix: SuggestedFileFix; directAccept?: boolean }
  | { command?: 'applyAllFileFixes'; type?: 'applyAllFileFixes'; fixes: SuggestedFileFix[] }
  | { command?: 'newSession'; type?: 'newSession' }
  | { command?: 'checkHealth'; type?: 'checkHealth' }
  | { command?: 'switchToBackend'; type?: 'switchToBackend' }
  | { command?: 'copyText'; type?: 'copyText'; text: string }
  | {
      command?: 'applySuggestedCode';
      type?: 'applySuggestedCode';
      messageId?: string;
      suggestedCode: string;
      fileContext?: FileContext | null;
    }
  | { command?: 'listSessions'; type?: 'listSessions'; limit?: number; offset?: number }
  | { command?: 'loadSession'; type?: 'loadSession'; sessionId: string }
  | { command?: 'deleteSession'; type?: 'deleteSession'; sessionId: string }
  | { command?: 'setAnalysisMode'; type?: 'setAnalysisMode'; analysisMode: AnalysisMode }
  | { command?: 'listDocuments'; type?: 'listDocuments' }
  | { command?: 'uploadDocument'; type?: 'uploadDocument' }
  | { command?: 'syncWorkspaceDocs'; type?: 'syncWorkspaceDocs' }
  | { command?: 'setDocsProjectFilter'; type?: 'setDocsProjectFilter'; projectOnly: boolean }
  | { command?: 'runSpecComplianceAudit'; type?: 'runSpecComplianceAudit' }
  | { command?: 'savePlaybook'; type?: 'savePlaybook'; messageId: string }
  | { command?: 'toggleDocumentSelection'; type?: 'toggleDocumentSelection'; documentId: string }
  | { command?: 'deleteDocument'; type?: 'deleteDocument'; documentId: string }
  | { command?: 'getLlmConfig'; type?: 'getLlmConfig' }
  | { command?: 'saveLlmConfig'; type?: 'saveLlmConfig'; config: LlmConfigUpdatePayload }
  | {
      command?: 'selectModel';
      type?: 'selectModel';
      provider: string;
      base_url: string;
      model: string;
      providerVaultId?: ProviderVaultId | 'ollama';
    }
  | {
      command?: 'saveProviderKey';
      type?: 'saveProviderKey';
      providerVaultId: ProviderVaultId;
      apiKey: string;
      activateModel?: { provider: string; base_url: string; model: string } | null;
    }
  | { command?: 'deleteProviderKey'; type?: 'deleteProviderKey'; providerVaultId: ProviderVaultId }
  | { command?: 'openProviderGuideUrl'; type?: 'openProviderGuideUrl'; url: string }
  | { command?: 'toggleAttachCapturedTerminal'; type?: 'toggleAttachCapturedTerminal'; attach?: boolean }
  | { command?: 'dismissCapturedTerminal'; type?: 'dismissCapturedTerminal' };

/**
 * Manages the AI Coding Mentor Webview Sidebar, in-memory session state,
 * context preview synchronization, AbortController cancellation, safe code apply/diff,
 * session history management, and communication with MentorApiClient.
 */
export class MentorSidebarProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = 'aiCodingMentor.chatView';

  private view?: vscode.WebviewView;
  private sessionId: string | null = null;
  private messages: ChatMessage[] = [];
  private isLoading = false;
  private loadingPhase = '';
  private selectedLevel: PedagogicalLevel = 'BASIC_HINT';
  private includeTerminal: boolean;
  private healthStatus: BackendHealthStatus;
  private activeAbortController: AbortController | null = null;
  private lastFailedRequest: PendingRetryPayload | null = null;
  private lastContextSnapshot: ContextSnapshot | null = null;
  private readonly selectionRanges = new Map<string, vscode.Range>();

  private sessionsList: SessionSummary[] = [];
  private historyLoading = false;
  private historyError: string | null = null;

  private analysisMode: AnalysisMode = 'AUTO';
  private userDocs: UserDocumentItem[] = [];
  private selectedDocumentIds = new Set<string>();
  private docsLoading = false;
  private docsError: string | null = null;
  private docsProjectOnly = false;
  private attachCapturedTerminal: boolean;

  constructor(
    private readonly contextCollector: ContextCollector,
    private readonly apiClient: MentorApiClient,
    private readonly diffProvider: SuggestedCodeContentProvider = new SuggestedCodeContentProvider(),
    private readonly getRuntimeSettings: () => SidebarRuntimeSettings = () => ({
      includeTerminalByDefault: false,
      autoCollectDiagnostics: true,
    }),
    private readonly onRequestSwitchToBackend?: () => Promise<void>,
    private readonly terminalCapture?: TerminalCaptureService,
    private readonly highlightManager?: EditorHighlightManager,
    private readonly extensionPath?: string,
    private readonly apiKeyVault: ApiKeyVault = new ApiKeyVault()
  ) {
    const initialInclude = Boolean(
      this.getRuntimeSettings().includeTerminalByDefault
    );
    this.includeTerminal = initialInclude;
    this.attachCapturedTerminal = initialInclude;
    this.healthStatus = this.apiClient.isMockMode()
      ? { mode: 'mock', status: 'mock', online: true }
      : { mode: 'backend', status: 'checking', online: false };
  }

  private async switchMockToBackend(): Promise<void> {
    if (this.onRequestSwitchToBackend) {
      await this.onRequestSwitchToBackend();
    }
    this.healthStatus = this.apiClient.isMockMode()
      ? { mode: 'mock', status: 'mock', online: true }
      : { mode: 'backend', status: 'checking', online: false };
    this.syncFullState();
    await this.refreshHealth();
    if (!this.apiClient.isMockMode()) {
      void this.handleListDocuments(true);
      return;
    }
    void vscode.window.showWarningMessage(
      'Vẫn còn cấu hình aiCodingMentor.useMockMode = true trong Settings. Hãy tắt thủ công trong Settings.',
      'Mở Settings'
    ).then((picked) => {
      if (picked === 'Mở Settings') {
        void vscode.commands.executeCommand(
          'workbench.action.openSettings',
          'aiCodingMentor.useMockMode'
        );
      }
    });
  }

  public resolveWebviewView(
    webviewView: vscode.WebviewView,
    _context: vscode.WebviewViewResolveContext,
    _token: vscode.CancellationToken
  ): void {
    this.view = webviewView;

    webviewView.webview.options = {
      enableScripts: true,
    };

    webviewView.webview.onDidReceiveMessage((msg: WebviewIncomingMessage) => {
      void this.handleWebviewMessage(msg);
    });

    webviewView.onDidChangeVisibility(() => {
      if (webviewView.visible) {
        this.syncFullState();
        void this.refreshHealth();
      }
    });

    webviewView.webview.html = this.getHtmlForWebview(webviewView.webview);
    void this.refreshHealth();
  }

  public async resetSession(): Promise<void> {
    this.cancelOngoingRequest();
    this.highlightManager?.clear();
    this.sessionId = null;
    this.messages = [];
    this.isLoading = false;
    this.loadingPhase = '';
    this.lastFailedRequest = null;
    this.lastContextSnapshot = null;
    this.selectionRanges.clear();
    this.syncFullState();
  }

  public refreshContextPreview(): void {
    if (!this.view) {
      return;
    }
    const { autoCollectDiagnostics } = this.getRuntimeSettings();
    const preview: ContextPreview | null = this.contextCollector.getPreview({
      autoCollectDiagnostics,
    });
    void this.view.webview.postMessage({
      type: 'contextUpdate',
      context: preview,
    });
  }

  public syncConfigurationChanges(): void {
    const { includeTerminalByDefault } = this.getRuntimeSettings();
    this.includeTerminal = Boolean(includeTerminalByDefault);
    this.attachCapturedTerminal = Boolean(includeTerminalByDefault);
    this.healthStatus = this.apiClient.isMockMode()
      ? { mode: 'mock', status: 'mock', online: true }
      : { mode: 'backend', status: 'checking', online: false };
    this.refreshContextPreview();
    this.syncFullState();
    void this.refreshHealth();
  }

  public refreshTerminalCapture(): void {
    const captured = this.terminalCapture?.getLatestError() ?? null;
    if (captured) {
      this.attachCapturedTerminal = true;
    }
    if (!this.view) {
      return;
    }
    void this.view.webview.postMessage({
      type: 'terminalCaptureUpdate',
      terminalCapture: this.buildCapturedTerminalSummary(captured),
      attachCapturedTerminal: this.attachCapturedTerminal,
    });
  }

  private buildCapturedTerminalSummary(
    captured: CapturedTerminalError | null
  ): {
    commandLine: string;
    exitCode: number | undefined;
    lineCount: number;
    capturedAt: string;
  } | null {
    if (!captured) {
      return null;
    }
    return {
      commandLine: captured.commandLine,
      exitCode: captured.exitCode,
      lineCount: captured.lineCount,
      capturedAt: captured.capturedAt,
    };
  }

  public async refreshHealth(): Promise<void> {
    this.healthStatus = await this.apiClient.checkHealth();
    if (this.view) {
      void this.view.webview.postMessage({
        type: 'healthUpdate',
        health: this.healthStatus,
      });
    }
  }

  public openFromEditorContext(): void {
    this.refreshContextPreview();
    if (!this.view) {
      return;
    }
    this.view.show?.(true);
    void this.view.webview.postMessage({
      type: 'focusInput',
    });
  }

  public async handleWebviewMessage(msg: WebviewIncomingMessage): Promise<void> {
    const action = msg?.command ?? msg?.type;
    try {
      switch (action) {
        case 'ready':
          this.syncFullState();
          await this.refreshHealth();
          void this.handleListDocuments(true);
          void this.handleGetLlmConfig();
          break;

        case 'newSession':
          await this.resetSession();
          break;

        case 'jumpToLocation': {
          const loc = (msg as { location?: CodeLocation }).location;
          if (loc && this.highlightManager) {
            await this.highlightManager.jumpToLocation(loc);
          }
          break;
        }

        case 'clearHighlights':
          this.highlightManager?.clear();
          break;

        case 'applyFileFix': {
          const payload = msg as { fix?: SuggestedFileFix; directAccept?: boolean };
          if (payload.fix) {
            await this.handleApplyFileFix(payload.fix, Boolean(payload.directAccept));
          }
          break;
        }

        case 'applyAllFileFixes': {
          const fixes = (msg as { fixes?: SuggestedFileFix[] }).fixes;
          if (Array.isArray(fixes)) {
            for (const fix of fixes) {
              await this.handleApplyFileFix(fix);
            }
          }
          break;
        }

        case 'checkHealth':
          if (this.apiClient.isMockMode() || this.healthStatus.mode === 'mock') {
            const choice = await vscode.window.showInformationMessage(
              'Đang chạy Mock Mode (giả lập cục bộ, không gọi Backend).',
              {
                modal: true,
                detail:
                  'Chọn "Kết nối Backend thật" để tắt Mock Mode ở cả User Settings & Workspace Settings và kết nối tới Backend.',
              },
              'Kết nối Backend thật',
              'Mở Settings'
            );
            if (choice === 'Kết nối Backend thật') {
              await this.switchMockToBackend();
              break;
            } else if (choice === 'Mở Settings') {
              void vscode.commands.executeCommand(
                'workbench.action.openSettings',
                'aiCodingMentor.useMockMode'
              );
            }
          }
          await this.refreshHealth();
          break;

        case 'switchToBackend':
          await this.switchMockToBackend();
          break;

        case 'copyText':
          if ('text' in msg && typeof msg.text === 'string' && msg.text.length > 0) {
            await vscode.env.clipboard.writeText(msg.text);
          }
          break;

        case 'sendMessage':
          if ('message' in msg) {
            await this.handleSendMessage(
              typeof msg.message === 'string' ? msg.message : '',
              msg.selectedLevel ?? this.selectedLevel,
              msg.terminalLog ?? null,
              msg.includeTerminal ?? this.includeTerminal
            );
          }
          break;

        case 'retryLast':
          if (this.lastFailedRequest && !this.isLoading) {
            const retryPayload = this.lastFailedRequest;
            this.analysisMode = retryPayload.analysisMode;
            this.selectedDocumentIds = new Set(retryPayload.selectedDocumentIds);
            await this.handleSendMessage(
              retryPayload.message,
              retryPayload.selectedLevel,
              retryPayload.rawTerminalLog,
              retryPayload.includeTerminal
            );
          }
          break;

        case 'escalateLevel':
          if ('targetLevel' in msg && msg.targetLevel && !this.isLoading) {
            await this.handleEscalateLevel(
              msg.targetLevel,
              msg.terminalLog ?? null,
              msg.includeTerminal ?? this.includeTerminal
            );
          }
          break;

        case 'cancelRequest':
          this.cancelOngoingRequest();
          break;

        case 'selectLevel':
          if ('selectedLevel' in msg && msg.selectedLevel) {
            this.selectedLevel = msg.selectedLevel;
          }
          break;

        case 'setIncludeTerminal':
          if ('includeTerminal' in msg) {
            this.includeTerminal = Boolean(msg.includeTerminal);
          }
          break;

        case 'applySuggestedCode':
          if ('suggestedCode' in msg && typeof msg.suggestedCode === 'string') {
            await this.handleApplySuggestedCode(
              msg.messageId,
              msg.suggestedCode,
              msg.fileContext ?? null
            );
          }
          break;

        case 'listSessions':
          await this.handleListSessions(
            'limit' in msg ? msg.limit : 20,
            'offset' in msg ? msg.offset : 0
          );
          break;

        case 'loadSession':
          if ('sessionId' in msg && typeof msg.sessionId === 'string') {
            await this.handleLoadSession(msg.sessionId);
          }
          break;

        case 'deleteSession':
          if ('sessionId' in msg && typeof msg.sessionId === 'string') {
            await this.handleDeleteSession(msg.sessionId);
          }
          break;

        case 'setAnalysisMode':
          if (
            'analysisMode' in msg &&
            (msg.analysisMode === 'AUTO' ||
              msg.analysisMode === 'STANDARD' ||
              msg.analysisMode === 'BUSINESS_DOCS')
          ) {
            this.analysisMode = msg.analysisMode;
            this.syncFullState();
          }
          break;

        case 'listDocuments':
          await this.handleListDocuments(false);
          break;

        case 'uploadDocument':
          await this.handleUploadDocument();
          break;

        case 'syncWorkspaceDocs':
          await this.handleSyncWorkspaceDocs();
          break;

        case 'setDocsProjectFilter': {
          const projectOnly = Boolean((msg as { projectOnly?: boolean }).projectOnly);
          this.docsProjectOnly = projectOnly;
          await this.handleListDocuments();
          break;
        }

        case 'runSpecComplianceAudit':
          await this.handleSpecComplianceAudit();
          break;

        case 'savePlaybook': {
          const messageId = (msg as { messageId?: string }).messageId;
          if (messageId) {
            await this.handleSavePlaybook(messageId);
          }
          break;
        }

        case 'getLlmConfig':
          await this.handleGetLlmConfig();
          break;

        case 'saveLlmConfig': {
          const cfg = (msg as { config?: LlmConfigUpdatePayload }).config;
          if (cfg) {
            await this.handleSaveLlmConfig(cfg);
          }
          break;
        }

        case 'selectModel': {
          const payload = msg as {
            provider?: string;
            base_url?: string;
            model?: string;
            providerVaultId?: ProviderVaultId | 'ollama';
          };
          if (payload.provider && payload.base_url && payload.model) {
            await this.handleSelectModel({
              provider: payload.provider,
              base_url: payload.base_url,
              model: payload.model,
              providerVaultId: payload.providerVaultId,
            });
          }
          break;
        }

        case 'saveProviderKey': {
          const payload = msg as {
            providerVaultId?: ProviderVaultId;
            apiKey?: string;
            activateModel?: { provider: string; base_url: string; model: string } | null;
          };
          if (payload.providerVaultId && typeof payload.apiKey === 'string') {
            await this.handleSaveProviderKey(
              payload.providerVaultId,
              payload.apiKey,
              payload.activateModel ?? null
            );
          }
          break;
        }

        case 'deleteProviderKey': {
          const providerVaultId = (msg as { providerVaultId?: ProviderVaultId }).providerVaultId;
          if (providerVaultId) {
            await this.handleDeleteProviderKey(providerVaultId);
          }
          break;
        }

        case 'openProviderGuideUrl': {
          const rawUrl = (msg as { url?: string }).url || '';
          const allowedUrls = new Set([
            'https://aistudio.google.com/apikey',
            'https://console.groq.com/keys',
            'https://openrouter.ai/keys',
            'https://ollama.com/download',
          ]);
          if (allowedUrls.has(rawUrl)) {
            await vscode.env.openExternal(vscode.Uri.parse(rawUrl));
          }
          break;
        }

        case 'toggleDocumentSelection':
          if ('documentId' in msg && typeof msg.documentId === 'string') {
            if (this.selectedDocumentIds.has(msg.documentId)) {
              this.selectedDocumentIds.delete(msg.documentId);
            } else {
              this.selectedDocumentIds.add(msg.documentId);
            }
            this.postDocsUpdate();
            this.syncFullState();
          }
          break;

        case 'deleteDocument':
          if ('documentId' in msg && typeof msg.documentId === 'string') {
            await this.handleDeleteDocument(msg.documentId);
          }
          break;

        case 'toggleAttachCapturedTerminal':
          this.attachCapturedTerminal =
            'attach' in msg && typeof msg.attach === 'boolean'
              ? msg.attach
              : !this.attachCapturedTerminal;
          this.syncFullState();
          break;

        case 'dismissCapturedTerminal':
          this.attachCapturedTerminal = false;
          this.terminalCapture?.clear();
          this.syncFullState();
          break;
      }
    } catch (error) {
      console.error('[AI Coding Mentor] Unhandled Webview message error:', error);
      this.isLoading = false;
      this.loadingPhase = '';
      this.activeAbortController = null;
      this.messages.push({
        id: randomUUID(),
        role: 'error',
        text:
          error instanceof Error
            ? `Lỗi xử lý Extension Host: ${error.message}`
            : 'Đã xảy ra lỗi không mong muốn ở Extension Host.',
        timestamp: this.formatTime(),
      });
      this.syncFullState();
    }
  }

  private cancelOngoingRequest(): void {
    if (this.activeAbortController) {
      this.activeAbortController.abort();
      this.activeAbortController = null;
    }
  }

  private inferLanguageFromTerminalLog(terminalLog: string | null): string {
    if (!terminalLog) {
      return 'python';
    }
    if (
      /\.py"|Traceback \(most recent call last\)|IndexError|ZeroDivisionError|KeyError|TypeError|SyntaxError/i.test(
        terminalLog
      )
    ) {
      return 'python';
    }
    if (/\.ts"|TypeScript/i.test(terminalLog)) {
      return 'typescript';
    }
    if (/\.js"|ReferenceError|node:internal/i.test(terminalLog)) {
      return 'javascript';
    }
    return 'python';
  }

  private getLevelNumberLabel(level: PedagogicalLevel): string {
    switch (level) {
      case 'BASIC_HINT':
        return 'Level 1';
      case 'DETAILED_EXPLANATION':
        return 'Level 2';
      case 'SOLUTION':
        return 'Level 3';
      default:
        return 'Level 1';
    }
  }

  private async handleSendMessage(
    rawMessage: string,
    level: PedagogicalLevel,
    rawTerminalLog: string | null = null,
    includeTerminal: boolean = true
  ): Promise<void> {
    if (this.isLoading) {
      return;
    }

    const trimmed = rawMessage.trim();
    if (!trimmed) {
      this.syncFullState();
      return;
    }

    this.selectedLevel = level;

    const extracted =
      rawTerminalLog && rawTerminalLog.trim().length > 0
        ? {
            message: trimmed,
            terminalLog: includeTerminal ? sanitizeTerminalLog(rawTerminalLog) : null,
          }
        : splitMessageAndTerminalLog(trimmed);
    const effectiveApiMessage = extracted.message || trimmed;
    const capturedError = this.terminalCapture?.getLatestError() ?? null;
    const sanitizedTerminalLog =
      extracted.terminalLog ??
      (this.attachCapturedTerminal && capturedError ? capturedError.sanitizedLog : null);
    const effectiveRawLog = rawTerminalLog ?? sanitizedTerminalLog;
    this.includeTerminal = Boolean(sanitizedTerminalLog);

    this.isLoading = true;
    this.loadingPhase = 'Đang thu thập ngữ cảnh...';
    this.syncFullState();

    const { autoCollectDiagnostics } = this.getRuntimeSettings();
    const collected =
      typeof this.contextCollector.collectSmart === 'function'
        ? await this.contextCollector.collectSmart({
            autoCollectDiagnostics,
            terminalLog: sanitizedTerminalLog,
            maxCodeLines: this.apiClient.getMaxCodeLines(),
          })
        : this.contextCollector.collect({ autoCollectDiagnostics });

    let code = '';
    let language = this.inferLanguageFromTerminalLog(sanitizedTerminalLog);
    let diagnostics: AnalyzeDebugRequest['diagnostics'] = [];
    let fileContext: FileContext = {
      relative_path: '(chưa mở file)',
      scope_mode: 'ACTIVE_FILE',
      start_line: 1,
      end_line: 1,
      document_version: 1,
    };
    let capturedSelectionRange: vscode.Range | null = null;
    let relatedContexts: RelatedCodeContext[] = [];

    if (collected.ok) {
      code = collected.data.code;
      language = collected.data.language;
      diagnostics = collected.data.diagnostics;
      fileContext = collected.data.file_context;
      capturedSelectionRange = collected.data.selectionRange;
      relatedContexts = collected.data.related_contexts ?? [];
    } else if (!this.apiClient.isMockMode()) {
      this.isLoading = false;
      this.loadingPhase = '';
      void vscode.window.showWarningMessage(collected.message);
      this.messages.push({
        id: randomUUID(),
        role: 'error',
        text: collected.message,
        retryable: false,
        timestamp: this.formatTime(),
      });
      this.syncFullState();
      if (this.view) {
        void this.view.webview.postMessage({
          type: 'restoreInput',
          text: trimmed,
        });
      }
      return;
    }

    const selectedDocIds = Array.from(this.selectedDocumentIds);
    this.lastContextSnapshot = {
      userMessage: effectiveApiMessage,
      code,
      language,
      diagnostics,
      fileContext,
      selectionRange: capturedSelectionRange,
      relatedContexts,
      rawTerminalLog: effectiveRawLog,
      includeTerminal: Boolean(sanitizedTerminalLog),
      analysisMode: this.analysisMode,
      selectedDocumentIds: selectedDocIds,
    };

    await this.executeAnalyzeRequest({
      displayMessage: trimmed,
      apiMessage: effectiveApiMessage,
      level,
      code,
      language,
      diagnostics,
      fileContext,
      capturedSelectionRange,
      relatedContexts,
      rawTerminalLog: effectiveRawLog,
      sanitizedTerminalLog,
      analysisMode: this.analysisMode,
      selectedDocumentIds: selectedDocIds,
      restoreTextOnOverflow: trimmed,
    });
  }

  private async handleEscalateLevel(
    targetLevel: PedagogicalLevel,
    rawTerminalLog: string | null,
    includeTerminal: boolean
  ): Promise<void> {
    if (this.isLoading) {
      return;
    }

    this.selectedLevel = targetLevel;
    this.includeTerminal = Boolean(includeTerminal);
    this.isLoading = true;
    this.loadingPhase = 'Đang thu thập ngữ cảnh nâng cấp...';
    this.syncFullState();

    const { autoCollectDiagnostics } = this.getRuntimeSettings();
    const snapshot = this.lastContextSnapshot;
    const effectiveRawLogForSmart =
      rawTerminalLog && rawTerminalLog.trim().length > 0
        ? rawTerminalLog
        : (snapshot?.rawTerminalLog ?? null);
    const collected =
      typeof this.contextCollector.collectSmart === 'function'
        ? await this.contextCollector.collectSmart({
            autoCollectDiagnostics,
            terminalLog: this.includeTerminal ? sanitizeTerminalLog(effectiveRawLogForSmart) : null,
            maxCodeLines: this.apiClient.getMaxCodeLines(),
          })
        : this.contextCollector.collect({ autoCollectDiagnostics });

    let code = '';
    let language = 'python';
    let diagnostics: AnalyzeDebugRequest['diagnostics'] = [];
    let fileContext: FileContext = {
      relative_path: '(chưa mở file)',
      scope_mode: 'ACTIVE_FILE',
      start_line: 1,
      end_line: 1,
      document_version: 1,
    };
    let capturedSelectionRange: vscode.Range | null = null;
    let relatedContexts: RelatedCodeContext[] = [];

    if (
      collected.ok &&
      (!snapshot ||
        collected.data.file_context.relative_path === snapshot.fileContext.relative_path)
    ) {
      const keepSnapshotSelection =
        snapshot &&
        snapshot.fileContext.scope_mode === 'SELECTION' &&
        collected.data.file_context.scope_mode === 'ACTIVE_FILE' &&
        collected.data.file_context.document_version === snapshot.fileContext.document_version;

      if (keepSnapshotSelection && snapshot) {
        code = snapshot.code;
        language = snapshot.language;
        diagnostics = collected.data.diagnostics;
        fileContext = snapshot.fileContext;
        capturedSelectionRange = snapshot.selectionRange;
        relatedContexts = snapshot.relatedContexts ?? collected.data.related_contexts ?? [];
      } else {
        code = collected.data.code;
        language = collected.data.language;
        diagnostics = collected.data.diagnostics;
        fileContext = collected.data.file_context;
        capturedSelectionRange = collected.data.selectionRange;
        relatedContexts = collected.data.related_contexts ?? [];
      }
    } else if (snapshot) {
      code = snapshot.code;
      language = snapshot.language;
      diagnostics = snapshot.diagnostics;
      fileContext = snapshot.fileContext;
      capturedSelectionRange = snapshot.selectionRange;
      relatedContexts = snapshot.relatedContexts ?? [];
    } else if (collected.ok) {
      code = collected.data.code;
      language = collected.data.language;
      diagnostics = collected.data.diagnostics;
      fileContext = collected.data.file_context;
      capturedSelectionRange = collected.data.selectionRange;
      relatedContexts = collected.data.related_contexts ?? [];
    } else if (!this.apiClient.isMockMode()) {
      this.isLoading = false;
      this.loadingPhase = '';
      this.messages.push({
        id: randomUUID(),
        role: 'error',
        text: collected.message,
        retryable: false,
        timestamp: this.formatTime(),
      });
      this.syncFullState();
      return;
    }

    const lastUserMessage = [...this.messages]
      .reverse()
      .find((m): m is UserChatMessage => m.role === 'user');
    const baseQuestion = (
      snapshot?.userMessage ||
      lastUserMessage?.text ||
      'Phân tích lỗi trong đoạn mã hiện tại.'
    ).trim();

    const effectiveRawLog =
      rawTerminalLog && rawTerminalLog.trim().length > 0
        ? rawTerminalLog
        : (snapshot?.rawTerminalLog ?? null);
    const sanitizedTerminalLog = this.includeTerminal
      ? sanitizeTerminalLog(effectiveRawLog)
      : null;

    const displayMessage =
      targetLevel === 'SOLUTION'
        ? 'Xem giải pháp (Level 3)'
        : 'Giải thích sâu hơn (Level 2)';
    const prefix =
      targetLevel === 'SOLUTION'
        ? 'Tiếp tục từ gợi ý và giải thích trước đó, hãy đưa ra hướng sửa và mã nguồn đề xuất tối thiểu cho vấn đề: '
        : 'Tiếp tục từ gợi ý trước đó, hãy giải thích chi tiết nguyên nhân và cách tự kiểm tra cho vấn đề: ';
    const apiMessage = `${prefix}${baseQuestion}`.slice(0, 4000);

    const escalatedAnalysisMode = this.analysisMode ?? snapshot?.analysisMode ?? 'AUTO';
    const escalatedDocIds =
      this.selectedDocumentIds.size > 0
        ? Array.from(this.selectedDocumentIds)
        : (snapshot?.selectedDocumentIds ?? []);

    this.lastContextSnapshot = {
      userMessage: baseQuestion,
      code,
      language,
      diagnostics,
      fileContext,
      selectionRange: capturedSelectionRange,
      relatedContexts,
      rawTerminalLog: effectiveRawLog,
      includeTerminal: this.includeTerminal,
      analysisMode: escalatedAnalysisMode,
      selectedDocumentIds: escalatedDocIds,
    };

    await this.executeAnalyzeRequest({
      displayMessage,
      apiMessage,
      level: targetLevel,
      code,
      language,
      diagnostics,
      fileContext,
      capturedSelectionRange,
      relatedContexts,
      rawTerminalLog: effectiveRawLog,
      sanitizedTerminalLog,
      analysisMode: escalatedAnalysisMode,
      selectedDocumentIds: escalatedDocIds,
      restoreTextOnOverflow: null,
    });
  }

  private async executeAnalyzeRequest(params: {
    displayMessage: string;
    apiMessage: string;
    level: PedagogicalLevel;
    code: string;
    language: string;
    diagnostics: AnalyzeDebugRequest['diagnostics'];
    fileContext: FileContext;
    capturedSelectionRange: vscode.Range | null;
    relatedContexts?: RelatedCodeContext[];
    rawTerminalLog: string | null;
    sanitizedTerminalLog: string | null;
    analysisMode: AnalysisMode;
    selectedDocumentIds: string[];
    restoreTextOnOverflow: string | null;
  }): Promise<void> {
    const {
      displayMessage,
      apiMessage,
      level,
      code,
      language,
      diagnostics,
      fileContext,
      capturedSelectionRange,
      relatedContexts = [],
      rawTerminalLog,
      sanitizedTerminalLog,
      analysisMode,
      selectedDocumentIds,
      restoreTextOnOverflow,
    } = params;

    const maxCodeLines = this.apiClient.getMaxCodeLines();
    const codeLineCount = code ? code.split(/\r?\n/).length : 0;
    if (codeLineCount > maxCodeLines) {
      this.isLoading = false;
      this.loadingPhase = '';
      const warningText =
        `Đoạn code đang chọn/mở có ${codeLineCount.toLocaleString('en-US')} dòng, vượt quá giới hạn ${maxCodeLines.toLocaleString('en-US')} dòng. ` +
        `Vui lòng bôi đen riêng hàm hoặc đoạn code chứa lỗi (SELECTION) trước khi gửi.`;
      void vscode.window.showWarningMessage(warningText);
      this.messages.push({
        id: randomUUID(),
        role: 'error',
        text: warningText,
        retryable: false,
        timestamp: this.formatTime(),
      });
      this.syncFullState();
      if (this.view && restoreTextOnOverflow) {
        void this.view.webview.postMessage({
          type: 'restoreInput',
          text: restoreTextOnOverflow,
        });
      }
      return;
    }

    const effectiveSelectedIds =
      analysisMode === 'STANDARD' ? [] : selectedDocumentIds;
    const payload: AnalyzeDebugRequest = {
      request_id: randomUUID(),
      session_id: this.sessionId,
      message: apiMessage,
      code,
      language,
      selected_level: level,
      diagnostics,
      terminal_log: sanitizedTerminalLog,
      file_context: fileContext,
      ...(relatedContexts.length > 0 ? { related_contexts: relatedContexts } : {}),
      use_user_docs: analysisMode !== 'STANDARD',
      analysis_mode: analysisMode,
      selected_document_ids: effectiveSelectedIds,
    };

    const payloadBytes = Buffer.byteLength(JSON.stringify(payload), 'utf8');
    if (payloadBytes > MAX_PAYLOAD_BYTES) {
      this.isLoading = false;
      this.loadingPhase = '';
      const warningText =
        `Cảnh báo kích thước gói tin (${payloadBytes.toLocaleString('en-US')} bytes vượt giới hạn 100 KB / ${MAX_PAYLOAD_BYTES.toLocaleString('en-US')} bytes). ` +
        `Đã dừng gửi: vui lòng bôi đen riêng hàm hoặc đoạn code chứa lỗi (SELECTION) thay vì gửi toàn bộ file.`;
      void vscode.window.showWarningMessage(warningText);
      this.messages.push({
        id: randomUUID(),
        role: 'error',
        text: warningText,
        retryable: false,
        timestamp: this.formatTime(),
      });
      this.syncFullState();
      if (this.view && restoreTextOnOverflow) {
        void this.view.webview.postMessage({
          type: 'restoreInput',
          text: restoreTextOnOverflow,
        });
      }
      return;
    }

    const userMessage: UserChatMessage = {
      id: randomUUID(),
      role: 'user',
      text: displayMessage,
      level,
      fileContext,
      errorCount: diagnostics.filter((d) => d.severity === 'Error').length,
      timestamp: this.formatTime(),
    };
    this.messages.push(userMessage);
    this.loadingPhase = `AI Mentor đang phân tích lỗi (${this.getLevelNumberLabel(level)})...`;
    this.syncFullState();

    const abortController = new AbortController();
    this.activeAbortController = abortController;

    this.lastFailedRequest = {
      message: apiMessage,
      selectedLevel: level,
      rawTerminalLog,
      includeTerminal: this.includeTerminal,
      analysisMode,
      selectedDocumentIds,
    };

    try {
      const response = await this.apiClient.analyzeDebug(
        payload,
        abortController.signal
      );
      this.sessionId = response.session_id;
      this.lastFailedRequest = null;

      const assistantId = response.request_id || randomUUID();
      if (capturedSelectionRange) {
        this.selectionRanges.set(assistantId, capturedSelectionRange);
      }

      const resolvedLevel = response.level ?? level;
      const assistantMessage: AssistantChatMessage = {
        id: assistantId,
        role: 'assistant',
        level: resolvedLevel,
        answer: response.answer,
        suggestedCode:
          resolvedLevel === 'SOLUTION' ? response.suggested_code : null,
        suggestedFixes:
          resolvedLevel === 'SOLUTION' && Array.isArray(response.suggested_fixes)
            ? response.suggested_fixes
            : [],
        references: Array.isArray(response.references) ? response.references : [],
        rootCauseAnalysis: response.root_cause_analysis ?? null,
        analysisMode: response.analysis_mode ?? 'STANDARD',
        usedUserDocs: Array.isArray(response.used_user_docs) ? response.used_user_docs : [],
        fileContext,
        timestamp: this.formatTime(),
      };
      this.highlightManager?.apply(response.root_cause_analysis ?? null);
      this.messages.push(assistantMessage);
      await this.refreshHealth();
    } catch (err) {
      if (isApiClientError(err) && err.code === 'ABORTED') {
        this.messages.push({
          id: randomUUID(),
          role: 'info',
          text: 'Đã dừng yêu cầu phân tích.',
          timestamp: this.formatTime(),
        });
      } else {
        if (isApiClientError(err) && err.code === 'SESSION_NOT_FOUND') {
          this.sessionId = null;
          void vscode.window.showWarningMessage(
            'Phiên hội thoại cũ không còn trên Backend (404 SESSION_NOT_FOUND). Đã tự động đặt lại phiên mới.'
          );
        }

        const errorText = isApiClientError(err)
          ? err.message
          : err instanceof Error
            ? err.message
            : 'Đã xảy ra lỗi không xác định khi phân tích.';

        const retryable = isApiClientError(err) ? err.retryable : true;
        const openDocsAction =
          isApiClientError(err) &&
          (err.code === 'USER_DOCS_REQUIRED' ||
            err.code === 'USER_DOCS_NOT_READY' ||
            err.code === 'USER_DOC_INVALID');

        this.messages.push({
          id: randomUUID(),
          role: 'error',
          text: errorText,
          retryable,
          openDocsAction,
          timestamp: this.formatTime(),
        });
        await this.refreshHealth();
      }
    } finally {
      if (this.activeAbortController === abortController) {
        this.activeAbortController = null;
      }
      this.isLoading = false;
      this.loadingPhase = '';
      this.syncFullState();
    }
  }

  private buildMergedContentForRange(
    doc: vscode.TextDocument,
    fixCode: string,
    startLine: number,
    endLine: number
  ): { mergedText: string; replaceRange: vscode.Range; replaceText: string } {
    const fullRange = new vscode.Range(
      new vscode.Position(0, 0),
      doc.lineAt(Math.max(0, doc.lineCount - 1)).range.end
    );
    const originalLines = doc.getText().split(/\r?\n/);
    const safeStart = Math.max(1, Math.min(doc.lineCount, startLine));
    let safeEnd = Math.max(safeStart, Math.min(doc.lineCount, endLine));
    const fixLines = fixCode.split(/\r?\n/);
    const fixLineCount = fixLines.length;

    // If root_cause pointed to a single line (e.g. `def get_rate():` at line 1)
    // but fixCode is a full function/file, expand safeEnd to cover the matching block.
    if (safeEnd === safeStart && fixLineCount > 1) {
      const startLineText = originalLines[safeStart - 1] ?? '';
      const baseIndent = startLineText.length - startLineText.trimStart().length;
      if (safeStart === 1 && fixLineCount >= doc.lineCount) {
        safeEnd = doc.lineCount;
      } else {
        let cursor = safeStart;
        while (cursor < doc.lineCount) {
          const nextLine = originalLines[cursor];
          if (nextLine.trim() === '') {
            cursor++;
            continue;
          }
          const nextIndent = nextLine.length - nextLine.trimStart().length;
          if (nextIndent > baseIndent) {
            cursor++;
          } else {
            break;
          }
        }
        safeEnd = Math.max(safeEnd, cursor);
      }
    }

    const targetSpan = safeEnd - safeStart + 1;
    const isFullFileFix =
      (safeStart === 1 && safeEnd >= doc.lineCount) ||
      (targetSpan < doc.lineCount * 0.5 && fixLineCount >= doc.lineCount * 0.8);

    if (isFullFileFix) {
      return {
        mergedText: fixCode,
        replaceRange: fullRange,
        replaceText: fixCode,
      };
    }

    const before = originalLines.slice(0, safeStart - 1);
    const after = originalLines.slice(safeEnd);
    const mergedText = [...before, fixCode, ...after].join('\n');
    const replaceRange = new vscode.Range(
      new vscode.Position(safeStart - 1, 0),
      doc.lineAt(safeEnd - 1).range.end
    );
    return {
      mergedText,
      replaceRange,
      replaceText: fixCode,
    };
  }

  private async handleApplyFileFix(
    fix: SuggestedFileFix,
    directAccept: boolean = false
  ): Promise<void> {
    if (!fix.relative_path || !fix.code) {
      return;
    }
    const openDoc = this.findOpenDocument(fix.relative_path);
    const targetUri =
      openDoc?.uri ?? (await this.resolveWorkspaceUri(fix.relative_path));

    if (!targetUri) {
      const fallbackUri = this.diffProvider.registerSuggestedContent(
        `${randomUUID()}-${fix.relative_path}`,
        fix.relative_path,
        fix.code
      );
      await vscode.window.showTextDocument(fallbackUri, { preview: false });
      void vscode.window.showWarningMessage(
        `Không tìm thấy tệp "${fix.relative_path}" trong workspace. Đã mở mã đề xuất ở tab riêng.`
      );
      return;
    }

    const targetDoc = openDoc ?? (await vscode.workspace.openTextDocument(targetUri));
    const { mergedText, replaceRange, replaceText } = this.buildMergedContentForRange(
      targetDoc,
      fix.code,
      fix.start_line,
      fix.end_line
    );

    const applyEditNow = async (): Promise<void> => {
      const freshDoc = await vscode.workspace.openTextDocument(targetUri);
      const edit = new vscode.WorkspaceEdit();
      edit.replace(freshDoc.uri, replaceRange, replaceText);
      const applied = await vscode.workspace.applyEdit(edit);
      if (applied) {
        this.highlightManager?.clear();
        await vscode.window.showTextDocument(freshDoc, { preview: false });
        void vscode.window.showInformationMessage(
          `Đã áp dụng bản sửa vào ${fix.relative_path} (nhấn Ctrl+Z để hoàn tác).`
        );
      } else {
        void vscode.window.showErrorMessage(
          `Không thể ghi bản sửa vào ${fix.relative_path}.`
        );
      }
    };

    if (directAccept) {
      await applyEditNow();
      return;
    }

    // Open side-by-side Diff View (Left: original with red deletions, Right: merged fix with green insertions)
    const suggestedUri = this.diffProvider.registerSuggestedContent(
      `${randomUUID()}-${fix.relative_path}`,
      fix.relative_path,
      mergedText
    );
    await vscode.commands.executeCommand(
      'vscode.diff',
      targetDoc.uri,
      suggestedUri,
      `So sánh sửa: ${fix.relative_path} (Trái: gốc / Phải: bản sửa)`
    );

    const choice = await vscode.window.showInformationMessage(
      `Xem Diff của ${fix.relative_path} (đỏ = phần bỏ, xanh = phần sửa). Chấp nhận thay thế vào code gốc?`,
      'Chấp nhận thay thế',
      'Để sau'
    );
    if (choice === 'Chấp nhận thay thế') {
      await applyEditNow();
    }
  }

  private async handleApplySuggestedCode(
    messageId: string | undefined,
    suggestedCode: string,
    payloadFileContext: FileContext | null
  ): Promise<void> {
    const matchedMsg = messageId
      ? this.messages.find(
          (m): m is AssistantChatMessage =>
            m.role === 'assistant' && m.id === messageId
        )
      : undefined;
    const fileContext = payloadFileContext ?? matchedMsg?.fileContext ?? null;
    const fixLocation =
      matchedMsg?.rootCauseAnalysis?.fix_location ??
      matchedMsg?.rootCauseAnalysis?.root_cause ??
      null;

    // If Root Cause fix targets a different file (File B or File C), open Diff View against that target file
    if (
      fixLocation &&
      fixLocation.relative_path &&
      (!fileContext ||
        fixLocation.relative_path.replace(/\\/g, '/').toLowerCase() !==
          fileContext.relative_path.replace(/\\/g, '/').toLowerCase())
    ) {
      const targetDoc = this.findOpenDocument(fixLocation.relative_path);
      const targetUri =
        targetDoc?.uri ?? (await this.resolveWorkspaceUri(fixLocation.relative_path));
      const suggestedUri = this.diffProvider.registerSuggestedContent(
        `${messageId || randomUUID()}-root-cause`,
        fixLocation.relative_path,
        suggestedCode
      );
      if (targetUri) {
        await this.handleApplyFileFix({
          relative_path: fixLocation.relative_path,
          start_line: fixLocation.start_line,
          end_line: fixLocation.end_line,
          code: suggestedCode,
        });
      } else {
        await vscode.window.showTextDocument(suggestedUri, { preview: false });
      }
      return;
    }

    if (!fileContext || fileContext.relative_path === '(chưa mở file)') {
      const uri = this.diffProvider.registerSuggestedContent(
        messageId || randomUUID(),
        'suggested-fix.txt',
        suggestedCode
      );
      await vscode.window.showTextDocument(uri, { preview: false });
      return;
    }

    const openDoc = this.findOpenDocument(fileContext.relative_path);
    const savedRange = messageId ? this.selectionRanges.get(messageId) : undefined;

    const canDirectApply =
      Boolean(openDoc) &&
      openDoc!.version === fileContext.document_version &&
      fileContext.scope_mode === 'SELECTION' &&
      fileContext.start_line >= 1 &&
      fileContext.end_line >= fileContext.start_line &&
      fileContext.end_line <= openDoc!.lineCount;

    if (canDirectApply && openDoc) {
      const targetRange =
        savedRange &&
        savedRange.end.line < openDoc.lineCount
          ? savedRange
          : new vscode.Range(
              fileContext.start_line - 1,
              0,
              fileContext.end_line - 1,
              openDoc.lineAt(fileContext.end_line - 1).text.length
            );

      const edit = new vscode.WorkspaceEdit();
      edit.replace(openDoc.uri, targetRange, suggestedCode);
      const applied = await vscode.workspace.applyEdit(edit);
      if (applied) {
        this.highlightManager?.clear();
        void vscode.window.showInformationMessage(
          `Đã áp dụng mã đề xuất vào ${fileContext.relative_path} (nhấn Ctrl+Z để hoàn tác).`
        );
        return;
      }
    }

    // Otherwise open Diff View (vscode.diff) safely without overwriting
    const originalUri =
      openDoc?.uri ?? (await this.resolveWorkspaceUri(fileContext.relative_path));
    const suggestedUri = this.diffProvider.registerSuggestedContent(
      messageId || randomUUID(),
      fileContext.relative_path,
      suggestedCode
    );

    if (originalUri) {
      const reasonNote = !openDoc
        ? 'Tệp gốc hiện không mở trong Editor'
        : openDoc.version !== fileContext.document_version
          ? 'Tệp gốc đã được chỉnh sửa sau khi gửi câu hỏi'
          : 'Phạm vi là toàn tệp (ACTIVE_FILE)';

      await vscode.commands.executeCommand(
        'vscode.diff',
        originalUri,
        suggestedUri,
        `So sánh sửa lỗi: ${fileContext.relative_path} (Trái: gốc / Phải: bản sửa)`
      );
      const acceptChoice = await vscode.window.showInformationMessage(
        `${reasonNote}. Xem Diff (đỏ = bỏ, xanh = sửa) và bấm Chấp nhận để thay thế vào ${fileContext.relative_path}.`,
        'Chấp nhận thay thế',
        'Để sau'
      );
      if (acceptChoice === 'Chấp nhận thay thế') {
        const freshDoc = await vscode.workspace.openTextDocument(originalUri);
        const { replaceRange, replaceText } = this.buildMergedContentForRange(
          freshDoc,
          suggestedCode,
          fileContext.start_line,
          fileContext.end_line
        );
        const edit = new vscode.WorkspaceEdit();
        edit.replace(freshDoc.uri, replaceRange, replaceText);
        if (await vscode.workspace.applyEdit(edit)) {
          this.highlightManager?.clear();
          await vscode.window.showTextDocument(freshDoc, { preview: false });
          void vscode.window.showInformationMessage(
            `Đã thay thế bản sửa vào ${fileContext.relative_path} (nhấn Ctrl+Z để hoàn tác).`
          );
        }
      }
    } else {
      await vscode.window.showTextDocument(suggestedUri, { preview: false });
      void vscode.window.showWarningMessage(
        `Không tìm thấy tệp gốc "${fileContext.relative_path}" trong workspace. Đã mở mã đề xuất ở tab riêng.`
      );
    }
  }

  private findOpenDocument(relativePath: string): vscode.TextDocument | undefined {
    const visibleMatch = vscode.window.visibleTextEditors?.find(
      (editor) =>
        !editor.document.isClosed &&
        vscode.workspace.asRelativePath(editor.document.uri) === relativePath
    );
    if (visibleMatch) {
      return visibleMatch.document;
    }

    const tabGroups = vscode.window.tabGroups?.all ?? [];
    for (const group of tabGroups) {
      for (const tab of group.tabs) {
        const input = tab.input as { uri?: vscode.Uri } | undefined;
        if (
          input?.uri &&
          vscode.workspace.asRelativePath(input.uri) === relativePath
        ) {
          const doc = vscode.workspace.textDocuments.find(
            (d) => !d.isClosed && d.uri.toString() === input.uri!.toString()
          );
          if (doc) {
            return doc;
          }
        }
      }
    }

    return undefined;
  }

  private async resolveWorkspaceUri(
    relativePath: string
  ): Promise<vscode.Uri | undefined> {
    const clean = relativePath.replace(/\\/g, '/').replace(/^\/+/, '').trim();
    if (!clean) {
      return undefined;
    }
    for (const folder of vscode.workspace.workspaceFolders ?? []) {
      if (vscode.Uri.joinPath && vscode.workspace.fs?.stat) {
        const candidate = vscode.Uri.joinPath(folder.uri, ...clean.split('/'));
        try {
          await vscode.workspace.fs.stat(candidate);
          return candidate;
        } catch {
          // continue
        }
      }
    }
    if (!vscode.workspace.findFiles) {
      return undefined;
    }
    const matches = await vscode.workspace.findFiles(clean, undefined, 1);
    if (matches[0]) {
      return matches[0];
    }
    const baseName = clean.split('/').pop();
    if (!baseName) {
      return undefined;
    }
    const fallback = await vscode.workspace.findFiles(
      `**/${baseName}`,
      '**/{node_modules,.venv,venv,.git,__pycache__}/**',
      1
    );
    return fallback[0];
  }

  private async handleListSessions(
    limit: number = 20,
    offset: number = 0
  ): Promise<void> {
    this.historyLoading = true;
    this.historyError = null;
    this.postHistoryUpdate();

    try {
      const res = await this.apiClient.listSessions(limit, offset);
      this.sessionsList = res.sessions;
    } catch (err) {
      this.historyError =
        err instanceof Error
          ? err.message
          : 'Không thể tải danh sách phiên hội thoại.';
    } finally {
      this.historyLoading = false;
      this.postHistoryUpdate();
    }
  }

  private async handleLoadSession(sessionId: string): Promise<void> {
    this.historyLoading = true;
    this.historyError = null;
    this.postHistoryUpdate();

    try {
      const detail = await this.apiClient.getSessionDetail(sessionId);
      this.cancelOngoingRequest();
      this.sessionId = detail.session_id;
      this.lastFailedRequest = null;
      this.selectionRanges.clear();
      this.isLoading = false;
      this.loadingPhase = '';

      this.messages = detail.messages.map((m) => {
        const level = this.normalizeLevel(m.level);
        const timestamp = this.formatIsoTime(m.created_at);
        if (m.role === 'user') {
          return {
            id: m.message_id || randomUUID(),
            role: 'user',
            text: m.content,
            level,
            fileContext: m.file_context ?? {
              relative_path: detail.title || '(phiên đã lưu)',
              scope_mode: 'ACTIVE_FILE',
              start_line: 1,
              end_line: 1,
              document_version: 1,
            },
            errorCount: 0,
            timestamp,
          } satisfies UserChatMessage;
        }
        return {
          id: m.message_id || randomUUID(),
          role: 'assistant',
          level,
          answer: m.content,
          suggestedCode:
            level === 'SOLUTION' ? (m.suggested_code ?? null) : null,
          references: Array.isArray(m.references) ? m.references : [],
          fileContext: m.file_context ?? null,
          timestamp,
        } satisfies AssistantChatMessage;
      });

      this.historyLoading = false;
      this.syncFullState();
      if (this.view) {
        void this.view.webview.postMessage({ type: 'closeHistory' });
      }
    } catch (err) {
      if (isApiClientError(err) && err.code === 'SESSION_NOT_FOUND') {
        this.sessionsList = this.sessionsList.filter(
          (s) => s.session_id !== sessionId
        );
      }
      this.historyLoading = false;
      this.historyError =
        err instanceof Error
          ? err.message
          : 'Không thể tải chi tiết phiên hội thoại.';
      this.postHistoryUpdate();
    }
  }

  private async handleDeleteSession(sessionId: string): Promise<void> {
    this.historyError = null;
    try {
      await this.apiClient.deleteSession(sessionId);
      this.sessionsList = this.sessionsList.filter(
        (s) => s.session_id !== sessionId
      );
      if (this.sessionId === sessionId) {
        this.sessionId = null;
      }
      this.postHistoryUpdate();
    } catch (err) {
      this.historyError =
        err instanceof Error ? err.message : 'Không thể xóa phiên hội thoại.';
      this.postHistoryUpdate();
    }
  }

  private postHistoryUpdate(): void {
    if (!this.view) {
      return;
    }
    void this.view.webview.postMessage({
      type: 'historyUpdate',
      history: {
        sessions: this.sessionsList,
        loading: this.historyLoading,
        error: this.historyError,
        activeSessionId: this.sessionId,
      },
    });
  }

  private getCurrentProjectName(): string | null {
    return vscode.workspace.workspaceFolders?.[0]?.name?.trim() || null;
  }

  private async handleListDocuments(silent: boolean = false): Promise<void> {
    if (!silent) {
      this.docsLoading = true;
      this.docsError = null;
      this.postDocsUpdate();
    }
    try {
      const projectFilter = this.docsProjectOnly ? this.getCurrentProjectName() : null;
      const res = await this.apiClient.listDocuments(undefined, projectFilter);
      this.userDocs = Array.isArray(res.documents) ? res.documents : [];
      const validReadyIds = new Set(
        this.userDocs
          .filter((doc) => doc.status === 'SUCCESS')
          .map((doc) => doc.document_id)
      );
      this.selectedDocumentIds = new Set(
        Array.from(this.selectedDocumentIds).filter((id) => validReadyIds.has(id))
      );
      this.docsLoading = false;
      this.postDocsUpdate();
      this.syncFullState();
    } catch (err) {
      this.docsLoading = false;
      if (!silent) {
        this.docsError =
          err instanceof Error ? err.message : 'Không thể tải danh sách tài liệu RAG.';
        this.postDocsUpdate();
      }
    }
  }

  private async handleUploadDocument(): Promise<void> {
    this.docsError = null;
    const picked = await vscode.window.showOpenDialog({
      title: 'Chọn tài liệu nghiệp vụ / RAG cá nhân (.pdf, .docx, .md, .txt)',
      canSelectMany: false,
      filters: {
        'Tài liệu RAG': ['pdf', 'docx', 'md', 'txt'],
      },
    });
    if (!picked || picked.length === 0) {
      return;
    }

    const fileUri = picked[0];
    this.docsLoading = true;
    this.postDocsUpdate();

    try {
      const rawBytes = await vscode.workspace.fs.readFile(fileUri);
      if (rawBytes.byteLength === 0) {
        throw new Error('Tệp được chọn bị rỗng.');
      }
      if (rawBytes.byteLength > 10 * 1024 * 1024) {
        throw new Error('Dung lượng tệp vượt quá giới hạn 10 MB.');
      }
      const fileName =
        fileUri.fsPath.split(/[\\/]/).pop() ||
        fileUri.path.split('/').pop() ||
        'document';
      const uploaded = await this.apiClient.uploadDocument(
        fileName,
        rawBytes,
        undefined,
        this.getCurrentProjectName()
      );
      this.userDocs = [
        uploaded,
        ...this.userDocs.filter((d) => d.document_id !== uploaded.document_id),
      ];
      if (uploaded.status === 'SUCCESS') {
        this.selectedDocumentIds.add(uploaded.document_id);
        this.analysisMode = 'BUSINESS_DOCS';
        void vscode.window.showInformationMessage(
          `Đã nạp tài liệu "${uploaded.file_name}" (${uploaded.chunk_count} chunks) và bật chế độ Business Docs.`
        );
      } else {
        this.docsError =
          uploaded.error_message ||
          `Xử lý tài liệu "${uploaded.file_name}" thất bại (${uploaded.status}).`;
      }
    } catch (err) {
      this.docsError =
        err instanceof Error ? err.message : 'Tải tài liệu RAG thất bại.';
    } finally {
      this.docsLoading = false;
      this.postDocsUpdate();
      this.syncFullState();
    }
  }

  private async handleDeleteDocument(documentId: string): Promise<void> {
    this.docsError = null;
    try {
      await this.apiClient.deleteDocument(documentId);
      this.userDocs = this.userDocs.filter((d) => d.document_id !== documentId);
      this.selectedDocumentIds.delete(documentId);
      this.postDocsUpdate();
      this.syncFullState();
    } catch (err) {
      this.docsError =
        err instanceof Error ? err.message : 'Không thể xóa tài liệu RAG.';
      this.postDocsUpdate();
    }
  }

  private async handleSyncWorkspaceDocs(): Promise<void> {
    if (!vscode.workspace.workspaceFolders || vscode.workspace.workspaceFolders.length === 0) {
      this.docsError = 'Chưa mở thư mục Workspace để đồng bộ tài liệu.';
      this.postDocsUpdate();
      return;
    }
    this.docsLoading = true;
    this.docsError = null;
    this.postDocsUpdate();

    try {
      const projectName = this.getCurrentProjectName();
      const found = await vscode.workspace.findFiles(
        '**/*.{md,txt,pdf,docx}',
        '**/{node_modules,.venv,venv,.git,dist,out,build,__pycache__,target,.data}/**',
        15
      );
      const existingByKey = new Set(
        this.userDocs.map((d) => `${d.file_name.toLowerCase()}:${d.file_size_bytes}`)
      );

      let uploadedCount = 0;
      let skippedCount = 0;
      for (const uri of found) {
        try {
          const rawBytes = await vscode.workspace.fs.readFile(uri);
          if (rawBytes.byteLength === 0 || rawBytes.byteLength > 10 * 1024 * 1024) {
            skippedCount++;
            continue;
          }
          const fileName =
            uri.fsPath.split(/[\\/]/).pop() || uri.path.split('/').pop() || 'document.md';
          const key = `${fileName.toLowerCase()}:${rawBytes.byteLength}`;
          if (existingByKey.has(key)) {
            skippedCount++;
            continue;
          }
          const doc = await this.apiClient.uploadDocument(
            fileName,
            rawBytes,
            undefined,
            projectName
          );
          if (doc.status === 'SUCCESS') {
            uploadedCount++;
            existingByKey.add(key);
            this.selectedDocumentIds.add(doc.document_id);
          }
        } catch {
          skippedCount++;
        }
      }

      await this.handleListDocuments(true);
      if (uploadedCount > 0) {
        this.analysisMode = 'BUSINESS_DOCS';
      }
      void vscode.window.showInformationMessage(
        `Đồng bộ Workspace hoàn tất: đã nạp ${uploadedCount} tài liệu mới, bỏ qua ${skippedCount} tệp đã có/không hợp lệ.`
      );
    } catch (err) {
      this.docsError =
        err instanceof Error ? err.message : 'Đồng bộ tài liệu Workspace thất bại.';
    } finally {
      this.docsLoading = false;
      this.postDocsUpdate();
      this.syncFullState();
    }
  }

  private async handleSavePlaybook(messageId: string): Promise<void> {
    const matched = this.messages.find(
      (m): m is AssistantChatMessage => m.role === 'assistant' && m.id === messageId
    );
    if (!matched) {
      return;
    }

    const fileBase = (matched.fileContext?.relative_path || 'debug')
      .replace(/[^A-Za-z0-9_.-]+/g, '_')
      .slice(0, 40);
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const fileName = `playbook_${fileBase}_${stamp}.md`;
    const rca = matched.rootCauseAnalysis;
    const lines: string[] = [
      `# Kinh nghiệm sửa lỗi: ${matched.fileContext?.relative_path || 'Workspace'}`,
      `- Thời gian: ${new Date().toLocaleString()}`,
      `- Dự án: ${this.getCurrentProjectName() || 'Chung'}`,
      `- Cấp độ: ${matched.level}`,
      '',
    ];
    if (rca?.crash_site) {
      lines.push(
        `## Crash Site`,
        `- Vị trí: \`${rca.crash_site.relative_path}:${rca.crash_site.start_line}\``,
        rca.crash_site.summary ? `- Mô tả: ${rca.crash_site.summary}` : '',
        ''
      );
    }
    if (rca?.root_cause) {
      lines.push(
        `## Root Cause`,
        `- Vị trí: \`${rca.root_cause.relative_path}:${rca.root_cause.start_line}\``,
        rca.root_cause.summary ? `- Nguyên nhân: ${rca.root_cause.summary}` : '',
        ''
      );
    }
    if (rca?.data_flow_trace && rca.data_flow_trace.length > 0) {
      lines.push('## Data-Flow Trace', ...rca.data_flow_trace.map((s) => `- ${s}`), '');
    }
    lines.push('## Phân tích & Bài học', matched.answer, '');
    if (matched.suggestedFixes && matched.suggestedFixes.length > 0) {
      lines.push('## Bản sửa tham khảo');
      for (const fix of matched.suggestedFixes) {
        lines.push(
          `### ${fix.relative_path} (dòng ${fix.start_line}–${fix.end_line})`,
          fix.summary ? fix.summary : '',
          '```',
          fix.code,
          '```',
          ''
        );
      }
    } else if (matched.suggestedCode) {
      lines.push('## Bản sửa tham khảo', '```', matched.suggestedCode, '```', '');
    }

    try {
      const contentBytes = Buffer.from(lines.join('\n'), 'utf8');
      const uploaded = await this.apiClient.uploadDocument(
        fileName,
        contentBytes,
        undefined,
        this.getCurrentProjectName()
      );
      this.userDocs = [
        uploaded,
        ...this.userDocs.filter((d) => d.document_id !== uploaded.document_id),
      ];
      this.postDocsUpdate();
      this.syncFullState();
      void vscode.window.showInformationMessage(
        `Đã lưu bài học "${fileName}" vào kho Tài liệu cá nhân (${uploaded.chunk_count} chunks).`
      );
    } catch (err) {
      void vscode.window.showErrorMessage(
        err instanceof Error ? err.message : 'Không thể lưu bài học vào kho RAG cá nhân.'
      );
    }
  }

  private async handleSpecComplianceAudit(): Promise<void> {
    const readyDocs = this.userDocs.filter((d) => d.status === 'SUCCESS');
    if (readyDocs.length === 0) {
      this.docsError = 'Cần ít nhất 1 tài liệu RAG hợp lệ để quét tuân thủ Spec.';
      this.postDocsUpdate();
      return;
    }
    this.analysisMode = 'BUSINESS_DOCS';
    this.postDocsUpdate();
    const auditPrompt =
      'Hãy đối chiếu toàn bộ mã nguồn hiện tại với tất cả các quy tắc nghiệp vụ trong tài liệu cá nhân đã chọn (Spec Compliance Audit). ' +
      'Liệt kê rõ từng quy tắc theo dạng checklist ✅ Đạt hoặc ❌ Vi phạm (kèm số dòng cụ thể và lý do), sau đó đề xuất bản sửa đầy đủ trong suggested_fixes cho mọi quy tắc bị vi phạm hoặc còn thiếu.';
    await this.handleSendMessage(auditPrompt, 'SOLUTION');
  }

  private async handleGetLlmConfig(): Promise<void> {
    if (!this.view) {
      return;
    }
    const keyVault = await this.apiKeyVault.getSummary();
    try {
      const config: LlmConfigState = await this.apiClient.getLlmConfig();
      void this.view.webview.postMessage({
        type: 'llmConfigUpdate',
        config,
        keyVault,
        saving: false,
        error: null,
        notice: null,
      });
    } catch (err) {
      void this.view.webview.postMessage({
        type: 'llmConfigUpdate',
        config: null,
        keyVault,
        saving: false,
        error: err instanceof Error ? err.message : 'Không đọc được cấu hình mô hình AI.',
        notice: null,
      });
    }
  }

  private async handleSelectModel(target: {
    provider: string;
    base_url: string;
    model: string;
    providerVaultId?: ProviderVaultId | 'ollama';
  }): Promise<void> {
    if (!this.view) {
      return;
    }
    const vaultId: ProviderVaultId | null =
      target.provider === 'ollama'
        ? null
        : target.providerVaultId && target.providerVaultId !== 'ollama'
          ? target.providerVaultId
          : detectProviderVaultId(target.provider, target.base_url);

    let apiKey: string | null = null;
    if (vaultId) {
      const storedKey = await this.apiKeyVault.getKey(vaultId);
      if (!storedKey) {
        const keyVault = await this.apiKeyVault.getSummary();
        void this.view.webview.postMessage({
          type: 'llmConfigUpdate',
          keyVault,
          saving: false,
          needApiKeyFor: vaultId,
          pendingModel: {
            provider: target.provider,
            base_url: target.base_url,
            model: target.model,
          },
          error: null,
          notice: `Chưa có API Key cho ${vaultId.toUpperCase()}. Nhập 1 lần bên dưới để tự lưu và kích hoạt ${target.model}.`,
        });
        return;
      }
      apiKey = storedKey;
    }

    const fallbacks = await this.apiKeyVault.buildFallbacks(vaultId ?? 'ollama');
    await this.handleSaveLlmConfig({
      provider: target.provider,
      base_url: target.base_url,
      model: target.model,
      api_key: apiKey,
      allow_remote: false,
      fallbacks,
    });
  }

  private async handleSaveProviderKey(
    providerVaultId: ProviderVaultId,
    apiKey: string,
    activateModel: { provider: string; base_url: string; model: string } | null
  ): Promise<void> {
    if (!this.view) {
      return;
    }
    const cleaned = apiKey.trim();
    if (!cleaned) {
      const keyVault = await this.apiKeyVault.getSummary();
      void this.view.webview.postMessage({
        type: 'llmConfigUpdate',
        keyVault,
        saving: false,
        error: 'Vui lòng dán API Key hợp lệ trước khi lưu.',
        notice: null,
      });
      return;
    }

    await this.apiKeyVault.setKey(providerVaultId, cleaned);

    if (activateModel) {
      const fallbacks = await this.apiKeyVault.buildFallbacks(providerVaultId);
      await this.handleSaveLlmConfig({
        provider: activateModel.provider,
        base_url: activateModel.base_url,
        model: activateModel.model,
        api_key: cleaned,
        allow_remote: false,
        fallbacks,
      });
      return;
    }

    // Sync updated fallback pool to Module 3 without changing active model
    try {
      const current = await this.apiClient.getLlmConfig();
      const activeVaultId =
        current.provider === 'ollama'
          ? 'ollama'
          : detectProviderVaultId(current.provider, current.base_url);
      const fallbacks = await this.apiKeyVault.buildFallbacks(activeVaultId);
      const activeKey =
        activeVaultId && activeVaultId !== 'ollama'
          ? (await this.apiKeyVault.getKey(activeVaultId)) || null
          : null;
      const updated = await this.apiClient.updateLlmConfig({
        provider: current.provider,
        base_url: current.base_url,
        model: current.model,
        api_key: activeKey,
        allow_remote: Boolean(current.allow_remote),
        fallbacks,
      });
      const keyVault = await this.apiKeyVault.getSummary();
      void this.view.webview.postMessage({
        type: 'llmConfigUpdate',
        config: updated,
        keyVault,
        saving: false,
        error: null,
        notice: `Đã lưu khóa ${providerVaultId.toUpperCase()} an toàn & cập nhật danh sách dự phòng Auto-Fallback.`,
      });
    } catch {
      const keyVault = await this.apiKeyVault.getSummary();
      void this.view.webview.postMessage({
        type: 'llmConfigUpdate',
        keyVault,
        saving: false,
        error: null,
        notice: `Đã lưu khóa ${providerVaultId.toUpperCase()} vào VS Code SecretStorage.`,
      });
    }
  }

  private async handleDeleteProviderKey(providerVaultId: ProviderVaultId): Promise<void> {
    if (!this.view) {
      return;
    }
    await this.apiKeyVault.deleteKey(providerVaultId);
    const keyVault = await this.apiKeyVault.getSummary();
    try {
      const current = await this.apiClient.getLlmConfig();
      const activeVaultId =
        current.provider === 'ollama'
          ? 'ollama'
          : detectProviderVaultId(current.provider, current.base_url);
      const fallbacks = await this.apiKeyVault.buildFallbacks(activeVaultId);
      const updated = await this.apiClient.updateLlmConfig({
        provider: current.provider,
        base_url: current.base_url,
        model: current.model,
        api_key: null,
        allow_remote: Boolean(current.allow_remote),
        fallbacks,
      });
      void this.view.webview.postMessage({
        type: 'llmConfigUpdate',
        config: updated,
        keyVault,
        saving: false,
        error: null,
        notice: `Đã xóa API Key của ${providerVaultId.toUpperCase()}.`,
      });
    } catch {
      void this.view.webview.postMessage({
        type: 'llmConfigUpdate',
        keyVault,
        saving: false,
        error: null,
        notice: `Đã xóa API Key của ${providerVaultId.toUpperCase()}.`,
      });
    }
  }

  private async handleSaveLlmConfig(payload: LlmConfigUpdatePayload): Promise<void> {
    if (!this.view) {
      return;
    }
    void this.view.webview.postMessage({
      type: 'llmConfigUpdate',
      saving: true,
      error: null,
      notice: null,
    });

    try {
      const vaultId = detectProviderVaultId(payload.provider, payload.base_url);
      let effectiveKey = payload.api_key;
      if (vaultId && effectiveKey && effectiveKey.trim().length > 0) {
        await this.apiKeyVault.setKey(vaultId, effectiveKey.trim());
      } else if (vaultId && !effectiveKey) {
        const stored = await this.apiKeyVault.getKey(vaultId);
        if (stored) {
          effectiveKey = stored;
        }
      }

      const fallbacks =
        payload.fallbacks ??
        (await this.apiKeyVault.buildFallbacks(
          payload.provider === 'ollama' ? 'ollama' : vaultId
        ));

      const effectivePayload: LlmConfigUpdatePayload = {
        ...payload,
        api_key: effectiveKey,
        fallbacks,
      };

      const savedEnvPaths = saveLlmConfigToEnvFiles({
        provider: effectivePayload.provider,
        baseUrl: effectivePayload.base_url,
        model: effectivePayload.model,
        apiKey: effectivePayload.api_key,
        allowRemote: effectivePayload.allow_remote,
        extensionPath: this.extensionPath,
      });

      const updated = await this.apiClient.updateLlmConfig(effectivePayload);
      const keyVault = await this.apiKeyVault.getSummary();
      await this.refreshHealth();

      const envSummary =
        savedEnvPaths.length > 0
          ? `Đã chuyển sang ${updated.model}`
          : `Đã chuyển runtime sang ${updated.model}`;
      const statusText =
        updated.llm_status === 'up'
          ? 'Sẵn sàng!'
          : updated.llm_status === 'auth_error'
            ? 'Cảnh báo: API Key không hợp lệ (auth_error).'
            : `Trạng thái: ${updated.llm_status || 'chưa xác định'}.`;

      void this.view.webview.postMessage({
        type: 'llmConfigUpdate',
        config: updated,
        keyVault,
        saving: false,
        needApiKeyFor: null,
        pendingModel: null,
        error: updated.llm_status === 'auth_error' ? statusText : null,
        notice: `${envSummary} · ${statusText}`,
      });
    } catch (err) {
      const keyVault = await this.apiKeyVault.getSummary();
      void this.view.webview.postMessage({
        type: 'llmConfigUpdate',
        keyVault,
        saving: false,
        error: err instanceof Error ? err.message : 'Lưu cấu hình mô hình AI thất bại.',
        notice: null,
      });
    }
  }

  private postDocsUpdate(): void {
    if (!this.view) {
      return;
    }
    void this.view.webview.postMessage({
      type: 'docsUpdate',
      docs: {
        documents: this.userDocs,
        selectedIds: Array.from(this.selectedDocumentIds),
        analysisMode: this.analysisMode,
        projectName: this.getCurrentProjectName(),
        projectOnly: this.docsProjectOnly,
        loading: this.docsLoading,
        error: this.docsError,
      },
    });
  }

  private normalizeLevel(raw: unknown): PedagogicalLevel {
    if (raw === 'DETAILED_EXPLANATION' || raw === 'Level 2') {
      return 'DETAILED_EXPLANATION';
    }
    if (raw === 'SOLUTION' || raw === 'Level 3') {
      return 'SOLUTION';
    }
    return 'BASIC_HINT';
  }

  private syncFullState(): void {
    if (!this.view) {
      return;
    }
    const { autoCollectDiagnostics } = this.getRuntimeSettings();
    const captured = this.terminalCapture?.getLatestError() ?? null;
    void this.view.webview.postMessage({
      type: 'stateSync',
      state: {
        sessionId: this.sessionId,
        messages: this.messages,
        isLoading: this.isLoading,
        loadingPhase: this.loadingPhase,
        selectedLevel: this.selectedLevel,
        includeTerminal: this.includeTerminal,
        analysisMode: this.analysisMode,
        selectedDocumentIds: Array.from(this.selectedDocumentIds),
        readyDocsCount: this.userDocs.filter((d) => d.status === 'SUCCESS').length,
        terminalCapture: this.buildCapturedTerminalSummary(captured),
        attachCapturedTerminal: this.attachCapturedTerminal,
        health: this.healthStatus,
        context: this.contextCollector.getPreview({ autoCollectDiagnostics }),
      },
    });
  }

  private formatTime(): string {
    return new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
    });
  }

  private formatIsoTime(iso?: string): string {
    if (!iso) {
      return this.formatTime();
    }
    const parsed = new Date(iso);
    if (Number.isNaN(parsed.getTime())) {
      return this.formatTime();
    }
    return parsed.toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
    });
  }

  private getHtmlForWebview(webview: vscode.Webview): string {
    const nonce = randomBytes(16).toString('hex');
    const isInitialMock = this.apiClient.isMockMode();
    const initialBadgeClass = isInitialMock ? 'mock' : 'checking';
    const initialBadgeText = isInitialMock ? 'MOCK MODE' : 'Đang kết nối...';
    const initialHealthJson = JSON.stringify(this.healthStatus).replace(/</g, '\\u003c');

    return /* html */ `<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <meta
    http-equiv="Content-Security-Policy"
    content="default-src 'none'; style-src ${webview.cspSource} 'nonce-${nonce}'; script-src 'nonce-${nonce}';"
  />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI Coding Mentor</title>
  <style nonce="${nonce}">
    :root {
      --radius: 6px;
      --gap: 8px;
    }

    * {
      box-sizing: border-box;
    }

    html, body {
      margin: 0;
      padding: 0;
      height: 100%;
      width: 100%;
      background-color: var(--vscode-sideBar-background, var(--vscode-editor-background));
      color: var(--vscode-foreground);
      font-family: var(--vscode-font-family);
      font-size: var(--vscode-font-size, 13px);
      line-height: 1.45;
    }

    .app {
      display: flex;
      flex-direction: column;
      height: 100vh;
      overflow: hidden;
      position: relative;
    }

    /* 1. Header Bar */
    .header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 8px 10px;
      border-bottom: 1px solid var(--vscode-panel-border, var(--vscode-sideBarSectionHeader-border, rgba(128, 128, 128, 0.25)));
      background-color: var(--vscode-sideBarSectionHeader-background, var(--vscode-editor-background));
      flex-shrink: 0;
    }

    .status-group {
      display: flex;
      align-items: center;
      gap: 6px;
      min-width: 0;
      flex: 1;
    }

    .header-actions {
      display: flex;
      align-items: center;
      gap: 4px;
      flex-shrink: 0;
    }

    .status-badge {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.02em;
      cursor: pointer;
      border: 1px solid transparent;
      user-select: none;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      max-width: 100%;
      background-color: var(--vscode-badge-background);
      color: var(--vscode-badge-foreground);
    }

    .status-badge.mock {
      background-color: var(--vscode-badge-background);
      color: var(--vscode-badge-foreground);
    }

    .status-badge.checking {
      background-color: rgba(128, 128, 128, 0.2);
      color: var(--vscode-descriptionForeground, var(--vscode-foreground));
      border-color: rgba(128, 128, 128, 0.35);
    }

    .mock-notice-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 6px 10px;
      font-size: 11px;
      border-bottom: 1px solid rgba(210, 153, 34, 0.45);
      background-color: rgba(210, 153, 34, 0.12);
      color: var(--vscode-foreground);
      flex-shrink: 0;
    }

    .mock-notice-bar[hidden] {
      display: none;
    }

    .status-badge.healthy {
      background-color: rgba(46, 160, 67, 0.2);
      color: var(--vscode-testing-iconPassed, #3fb950);
      border-color: rgba(46, 160, 67, 0.45);
    }

    .status-badge.degraded {
      background-color: rgba(210, 153, 34, 0.2);
      color: var(--vscode-editorWarning-foreground, #d29922);
      border-color: rgba(210, 153, 34, 0.5);
    }

    .status-badge.unhealthy {
      background-color: rgba(248, 81, 73, 0.18);
      color: var(--vscode-errorForeground, #f85149);
      border-color: rgba(248, 81, 73, 0.45);
    }

    .status-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background-color: currentColor;
      flex-shrink: 0;
    }

    .btn-secondary {
      background-color: var(--vscode-button-secondaryBackground, rgba(128, 128, 128, 0.2));
      color: var(--vscode-button-secondaryForeground, var(--vscode-foreground));
      border: 1px solid var(--vscode-panel-border, transparent);
      border-radius: 4px;
      padding: 3px 7px;
      font-size: 11px;
      cursor: pointer;
      white-space: nowrap;
    }

    .btn-secondary:hover:not(:disabled) {
      background-color: var(--vscode-button-secondaryHoverBackground, rgba(128, 128, 128, 0.35));
    }

    .btn-secondary:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }

    .btn-secondary.active-toggle {
      border-color: var(--vscode-focusBorder, var(--vscode-button-background));
      font-weight: 600;
    }

    /* 2. Context Indicator */
    .context-bar {
      padding: 7px 10px;
      border-bottom: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.2));
      background-color: var(--vscode-editorWidget-background, var(--vscode-editor-background));
      font-size: 11.5px;
      display: flex;
      flex-direction: column;
      gap: 4px;
      flex-shrink: 0;
    }

    .context-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      flex-wrap: wrap;
    }

    .context-file {
      font-weight: 600;
      color: var(--vscode-foreground);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      max-width: 100%;
    }

    .context-meta {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }

    .pill {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 1px 6px;
      border-radius: 4px;
      font-size: 10.5px;
      background-color: var(--vscode-textBlockQuote-background, rgba(128, 128, 128, 0.15));
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.25));
      color: var(--vscode-descriptionForeground, var(--vscode-foreground));
    }

    .pill.has-errors {
      color: var(--vscode-errorForeground, #f85149);
      border-color: rgba(248, 81, 73, 0.4);
    }

    .pill.no-errors {
      color: var(--vscode-testing-iconPassed, #3fb950);
    }

    .context-empty {
      color: var(--vscode-descriptionForeground);
      font-style: italic;
    }

    /* History Panel */
    .history-panel {
      flex: 1;
      overflow-y: auto;
      padding: 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }

    .history-panel[hidden] {
      display: none;
    }

    .history-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.25));
    }

    .history-title {
      font-weight: 600;
      font-size: 12.5px;
    }

    .history-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .history-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 7px 9px;
      border-radius: var(--radius);
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.25));
      background-color: var(--vscode-editor-background);
      cursor: pointer;
    }

    .history-item:hover {
      background-color: var(--vscode-list-hoverBackground, rgba(128, 128, 128, 0.16));
    }

    .history-item.active {
      border-color: var(--vscode-focusBorder, var(--vscode-button-background));
    }

    .history-item-main {
      min-width: 0;
      flex: 1;
    }

    .history-item-title {
      font-weight: 600;
      font-size: 12px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .history-item-meta {
      font-size: 10.5px;
      color: var(--vscode-descriptionForeground);
    }

    .history-delete-btn {
      background: transparent;
      color: var(--vscode-errorForeground, #f85149);
      border: 1px solid rgba(248, 81, 73, 0.35);
      border-radius: 3px;
      padding: 2px 6px;
      font-size: 10.5px;
      cursor: pointer;
      flex-shrink: 0;
    }

    .history-delete-btn:hover {
      background-color: rgba(248, 81, 73, 0.15);
    }

    /* 3. Chat Thread */
    .chat-thread {
      flex: 1;
      overflow-y: auto;
      padding: 10px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }

    .chat-thread[hidden] {
      display: none;
    }

    .empty-state {
      margin: auto 0;
      padding: 14px;
      border-radius: var(--radius);
      border: 1px dashed var(--vscode-panel-border, rgba(128, 128, 128, 0.35));
      color: var(--vscode-descriptionForeground);
      text-align: left;
      font-size: 12px;
    }

    .empty-state h3 {
      margin: 0 0 6px 0;
      font-size: 13px;
      color: var(--vscode-foreground);
    }

    .empty-state ul {
      margin: 6px 0 0 16px;
      padding: 0;
    }

    .msg {
      display: flex;
      flex-direction: column;
      gap: 6px;
      padding: 9px 10px;
      border-radius: var(--radius);
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.22));
      word-break: break-word;
    }

    .msg.user {
      background-color: var(--vscode-textBlockQuote-background, rgba(128, 128, 128, 0.12));
      border-left: 3px solid var(--vscode-button-background);
    }

    .msg.assistant {
      background-color: var(--vscode-editor-background);
    }

    .msg.error {
      background-color: rgba(248, 81, 73, 0.12);
      border-color: var(--vscode-errorForeground, #f85149);
      color: var(--vscode-errorForeground, #f85149);
    }

    .msg.info {
      background-color: var(--vscode-editorWidget-background, rgba(128, 128, 128, 0.1));
      border-style: dashed;
      color: var(--vscode-descriptionForeground);
      font-size: 12px;
    }

    .msg-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 11px;
      color: var(--vscode-descriptionForeground);
    }

    .msg-role {
      font-weight: 600;
      color: var(--vscode-foreground);
    }

    .msg.error .msg-role {
      color: var(--vscode-errorForeground, #f85149);
    }

    .msg-level-tag {
      font-size: 10px;
      padding: 1px 5px;
      border-radius: 3px;
      background-color: var(--vscode-badge-background);
      color: var(--vscode-badge-foreground);
    }

    .msg-actions {
      display: flex;
      align-items: center;
      gap: 6px;
      margin-top: 2px;
    }

    .retry-btn {
      background-color: var(--vscode-button-secondaryBackground, rgba(128, 128, 128, 0.25));
      color: var(--vscode-foreground);
      border: 1px solid var(--vscode-errorForeground, #f85149);
      border-radius: 4px;
      padding: 3px 9px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }

    .retry-btn:hover {
      background-color: rgba(248, 81, 73, 0.22);
    }

    .escalate-btn {
      background-color: var(--vscode-button-secondaryBackground, rgba(128, 128, 128, 0.2));
      color: var(--vscode-button-secondaryForeground, var(--vscode-foreground));
      border: 1px solid var(--vscode-button-background, rgba(14, 99, 156, 0.6));
      border-radius: 4px;
      padding: 4px 10px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }

    .escalate-btn:hover {
      background-color: var(--vscode-button-background);
      color: var(--vscode-button-foreground);
    }

    .msg-body p {
      margin: 0 0 6px 0;
    }

    .msg-body p:last-child {
      margin-bottom: 0;
    }

    .msg-body h1, .msg-body h2, .msg-body h3 {
      margin: 6px 0 4px 0;
      font-size: 12.5px;
      font-weight: 700;
    }

    .msg-body ul, .msg-body ol {
      margin: 4px 0 6px 18px;
      padding: 0;
    }

    .msg-body li {
      margin-bottom: 2px;
    }

    .msg-body code.inline-code {
      font-family: var(--vscode-editor-font-family, monospace);
      font-size: 0.92em;
      padding: 1px 4px;
      border-radius: 3px;
      background-color: var(--vscode-textCodeBlock-background, rgba(128, 128, 128, 0.2));
    }

    .code-card {
      margin: 6px 0;
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.3));
      border-radius: 5px;
      overflow: hidden;
      background-color: var(--vscode-textCodeBlock-background, var(--vscode-editor-background));
    }

    .code-card-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 4px 8px;
      font-size: 11px;
      color: var(--vscode-descriptionForeground);
      border-bottom: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.22));
      background-color: rgba(128, 128, 128, 0.08);
    }

    .code-card pre {
      margin: 0;
      padding: 8px;
      overflow-x: auto;
      font-family: var(--vscode-editor-font-family, monospace);
      font-size: 12px;
      line-height: 1.4;
    }

    .copy-btn, .apply-btn {
      background: transparent;
      color: var(--vscode-textLink-foreground, var(--vscode-foreground));
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.35));
      border-radius: 3px;
      padding: 2px 7px;
      font-size: 10.5px;
      cursor: pointer;
    }

    .copy-btn:hover, .apply-btn:hover {
      background-color: var(--vscode-toolbar-hoverBackground, rgba(128, 128, 128, 0.2));
    }

    .apply-btn {
      color: var(--vscode-testing-iconPassed, #3fb950);
      border-color: rgba(46, 160, 67, 0.5);
      font-weight: 600;
    }

    .accept-fix-btn {
      background: rgba(46, 160, 67, 0.18);
      color: var(--vscode-testing-iconPassed, #3fb950);
      border: 1px solid rgba(46, 160, 67, 0.55);
      border-radius: 4px;
      padding: 2px 8px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }

    .accept-fix-btn:hover {
      background: rgba(46, 160, 67, 0.32);
    }

    .fix-summary {
      font-size: 11px;
      color: var(--vscode-descriptionForeground);
      padding: 5px 8px 2px;
      line-height: 1.4;
    }

    .rca-card {
      margin: 6px 0 8px;
      padding: 7px 9px;
      border-radius: 6px;
      background: var(--vscode-editorWidget-background, rgba(255, 255, 255, 0.03));
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.28));
      border-left: 3px solid #f0b429;
    }

    .rca-pills {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }

    .rca-pill {
      appearance: none;
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-family: var(--vscode-editor-font-family, monospace);
      line-height: 1.3;
      cursor: pointer;
      transition: background-color 0.15s ease, border-color 0.15s ease;
    }

    .rca-pill-crash {
      background: rgba(244, 67, 54, 0.14);
      border: 1px solid rgba(244, 67, 54, 0.45);
      color: #ff8a80;
    }

    .rca-pill-crash:hover {
      background: rgba(244, 67, 54, 0.26);
      border-color: rgba(244, 67, 54, 0.75);
    }

    .rca-pill-root {
      background: rgba(240, 180, 41, 0.14);
      border: 1px solid rgba(240, 180, 41, 0.45);
      color: #ffd54f;
    }

    .rca-pill-root:hover {
      background: rgba(240, 180, 41, 0.26);
      border-color: rgba(240, 180, 41, 0.75);
    }

    .rca-dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      flex-shrink: 0;
    }

    .rca-dot-crash {
      background: #f44336;
    }

    .rca-dot-root {
      background: #f0b429;
    }

    .rca-trace {
      margin: 7px 0 0;
      padding-left: 16px;
      font-size: 11px;
      color: var(--vscode-descriptionForeground);
      line-height: 1.45;
    }

    .rca-trace li + li {
      margin-top: 2px;
    }

    .model-form {
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding: 4px 0;
    }

    .model-field {
      display: flex;
      flex-direction: column;
      gap: 3px;
    }

    .model-field label {
      font-size: 11px;
      font-weight: 600;
      color: var(--vscode-foreground);
    }

    .model-field input,
    .model-field select {
      width: 100%;
      box-sizing: border-box;
      padding: 5px 8px;
      border-radius: 4px;
      border: 1px solid var(--vscode-input-border, rgba(128, 128, 128, 0.35));
      background: var(--vscode-input-background);
      color: var(--vscode-input-foreground);
      font-size: 12px;
      font-family: inherit;
    }

    .model-guide-box {
      padding: 8px 10px;
      border-radius: 6px;
      background: rgba(55, 148, 255, 0.08);
      border: 1px solid rgba(55, 148, 255, 0.28);
      font-size: 11px;
      line-height: 1.45;
      color: var(--vscode-foreground);
    }

    .model-guide-box ol {
      margin: 4px 0 6px 16px;
      padding: 0;
    }

    .model-guide-link {
      background: transparent;
      border: 1px solid rgba(55, 148, 255, 0.5);
      color: var(--vscode-textLink-foreground, #4daafc);
      border-radius: 4px;
      padding: 3px 8px;
      font-size: 11px;
      cursor: pointer;
    }

    .model-guide-link:hover {
      background: rgba(55, 148, 255, 0.16);
    }

    .model-notice {
      font-size: 11px;
      padding: 6px 8px;
      border-radius: 4px;
      background: rgba(63, 185, 80, 0.14);
      border: 1px solid rgba(63, 185, 80, 0.4);
      color: var(--vscode-testing-iconPassed, #3fb950);
    }

    /* 4. Special Mentor Blocks */
    .suggested-fix {
      margin-top: 4px;
      border: 1px solid var(--vscode-testing-iconPassed, rgba(46, 160, 67, 0.55));
      border-radius: 5px;
      overflow: hidden;
      background-color: var(--vscode-textCodeBlock-background, var(--vscode-editor-background));
    }

    .suggested-fix-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 5px 8px;
      font-size: 11px;
      font-weight: 600;
      color: var(--vscode-testing-iconPassed, #3fb950);
      background-color: rgba(46, 160, 67, 0.12);
      border-bottom: 1px solid rgba(46, 160, 67, 0.3);
    }

    .suggested-fix-actions {
      display: flex;
      align-items: center;
      gap: 4px;
    }

    .suggested-fix pre {
      margin: 0;
      padding: 8px;
      overflow-x: auto;
      font-family: var(--vscode-editor-font-family, monospace);
      font-size: 12px;
      line-height: 1.4;
    }

    .references-box {
      margin-top: 4px;
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.25));
      border-radius: 5px;
      background-color: var(--vscode-editorWidget-background, rgba(128, 128, 128, 0.06));
      padding: 5px 8px;
      font-size: 11.5px;
    }

    .references-box summary {
      cursor: pointer;
      font-weight: 600;
      color: var(--vscode-foreground);
      user-select: none;
    }

    .ref-list {
      margin-top: 6px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .ref-item {
      padding: 6px;
      border-radius: 4px;
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.2));
      background-color: var(--vscode-editor-background);
    }

    .ref-title {
      font-weight: 600;
      margin-bottom: 2px;
    }

    .ref-meta {
      font-size: 10.5px;
      color: var(--vscode-descriptionForeground);
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }

    /* Loading indicator */
    .loading-indicator {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 8px 10px;
      border-radius: var(--radius);
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.25));
      background-color: var(--vscode-editor-background);
      font-size: 12px;
      color: var(--vscode-descriptionForeground);
    }

    .loading-left {
      display: flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
    }

    .spinner {
      width: 14px;
      height: 14px;
      border: 2px solid rgba(128, 128, 128, 0.3);
      border-top-color: var(--vscode-button-background);
      border-radius: 50%;
      animation: spin 0.8s linear infinite;
      flex-shrink: 0;
    }

    .cancel-btn {
      background: transparent;
      color: var(--vscode-errorForeground, #f85149);
      border: 1px solid rgba(248, 81, 73, 0.5);
      border-radius: 4px;
      padding: 2px 8px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
      flex-shrink: 0;
    }

    .cancel-btn:hover {
      background-color: rgba(248, 81, 73, 0.15);
    }

    @keyframes spin {
      to { transform: rotate(360deg); }
    }

    /* 5. Input Controls */
    .composer {
      padding: 8px 10px 10px;
      border-top: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.25));
      background-color: var(--vscode-sideBar-background, var(--vscode-editor-background));
      display: flex;
      flex-direction: column;
      gap: 8px;
      flex-shrink: 0;
    }

    .level-selector {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 4px;
    }

    .level-btn {
      padding: 5px 4px;
      border-radius: 4px;
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.35));
      background-color: var(--vscode-input-background);
      color: var(--vscode-foreground);
      font-size: 10.5px;
      line-height: 1.25;
      cursor: pointer;
      text-align: center;
      transition: background-color 0.12s ease;
    }

    .level-btn:hover:not(:disabled) {
      background-color: var(--vscode-list-hoverBackground, rgba(128, 128, 128, 0.18));
    }

    .level-btn.active {
      background-color: var(--vscode-button-background);
      color: var(--vscode-button-foreground);
      border-color: var(--vscode-button-background);
      font-weight: 600;
    }

    .level-btn:disabled {
      opacity: 0.6;
      cursor: not-allowed;
    }

    .level-caption {
      font-size: 11px;
      color: var(--vscode-descriptionForeground);
    }

    .input-row {
      display: flex;
      gap: 6px;
      align-items: flex-end;
    }

    textarea {
      flex: 1;
      resize: vertical;
      min-height: 52px;
      max-height: 150px;
      padding: 7px 8px;
      border-radius: 4px;
      border: 1px solid var(--vscode-input-border, var(--vscode-panel-border, rgba(128, 128, 128, 0.35)));
      background-color: var(--vscode-input-background);
      color: var(--vscode-input-foreground);
      font-family: var(--vscode-font-family);
      font-size: var(--vscode-font-size, 13px);
      outline: none;
    }

    textarea:focus {
      border-color: var(--vscode-focusBorder);
    }

    textarea::placeholder {
      color: var(--vscode-input-placeholderForeground);
    }

    .send-btn {
      background-color: var(--vscode-button-background);
      color: var(--vscode-button-foreground);
      border: none;
      border-radius: 4px;
      padding: 8px 12px;
      font-weight: 600;
      font-size: 12px;
      cursor: pointer;
      height: 34px;
      white-space: nowrap;
    }

    .send-btn:hover:not(:disabled) {
      background-color: var(--vscode-button-hoverBackground);
    }

    .send-btn:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }

    /* Docs Panel & Mode / Terminal Strip */
    .docs-mode-bar {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 4px;
    }

    .mode-btn {
      padding: 4px 4px;
      border-radius: 4px;
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.35));
      background-color: var(--vscode-input-background);
      color: var(--vscode-foreground);
      font-size: 10.5px;
      cursor: pointer;
      text-align: center;
    }

    .mode-btn.active {
      background-color: var(--vscode-button-background);
      color: var(--vscode-button-foreground);
      border-color: var(--vscode-button-background);
      font-weight: 600;
    }

    .docs-hint {
      font-size: 11px;
      color: var(--vscode-descriptionForeground);
      line-height: 1.35;
    }

    .doc-item {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 8px;
      padding: 7px 9px;
      border-radius: var(--radius);
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.25));
      background-color: var(--vscode-editor-background);
    }

    .doc-item.selected {
      border-color: var(--vscode-focusBorder, var(--vscode-button-background));
    }

    .doc-select-label {
      display: flex;
      align-items: flex-start;
      gap: 7px;
      min-width: 0;
      flex: 1;
      cursor: pointer;
    }

    .doc-status-badge {
      display: inline-block;
      font-size: 9.5px;
      font-weight: 600;
      padding: 1px 5px;
      border-radius: 3px;
      margin-left: 4px;
    }

    .doc-status-badge.success {
      background-color: rgba(63, 185, 80, 0.16);
      color: var(--vscode-testing-iconPassed, #3fb950);
    }

    .doc-status-badge.failed {
      background-color: rgba(248, 81, 73, 0.16);
      color: var(--vscode-errorForeground, #f85149);
    }

    .doc-status-badge.processing {
      background-color: rgba(210, 153, 34, 0.18);
      color: var(--vscode-editorWarning-foreground, #cca700);
    }

    .composer-strip {
      display: flex;
      flex-direction: column;
      gap: 5px;
    }

    .mode-summary-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      flex-wrap: wrap;
    }

    .mode-pill-btn {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 10.5px;
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.35));
      background-color: var(--vscode-textBlockQuote-background, rgba(128, 128, 128, 0.15));
      color: var(--vscode-foreground);
      cursor: pointer;
    }

    .mode-pill-btn.business {
      border-color: var(--vscode-button-background);
      color: var(--vscode-textLink-foreground, #3794ff);
      font-weight: 600;
    }

    .terminal-capture-bar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 4px 7px;
      border-radius: 4px;
      font-size: 10.5px;
      border: 1px solid rgba(210, 153, 34, 0.45);
      background-color: rgba(210, 153, 34, 0.1);
    }

    .terminal-capture-info {
      min-width: 0;
      flex: 1;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .terminal-capture-actions {
      display: flex;
      align-items: center;
      gap: 4px;
      flex-shrink: 0;
    }

    .mini-toggle-btn {
      padding: 1px 6px;
      font-size: 10px;
      border-radius: 3px;
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.4));
      background: transparent;
      color: var(--vscode-foreground);
      cursor: pointer;
    }

    .mini-toggle-btn.active {
      background-color: var(--vscode-button-background);
      color: var(--vscode-button-foreground);
      border-color: var(--vscode-button-background);
      font-weight: 600;
    }

    .used-docs-banner {
      font-size: 10.5px;
      color: var(--vscode-textLink-foreground, #3794ff);
      padding: 3px 6px;
      border-radius: 3px;
      background-color: rgba(55, 148, 255, 0.08);
      border-left: 2px solid var(--vscode-textLink-foreground, #3794ff);
    }

    /* Minimalist Model Picker & Key Vault */
    .model-picker-shell {
      display: flex;
      flex-direction: column;
      background-color: var(--vscode-menu-background, var(--vscode-editorWidget-background, #1e1e1e));
      border: 1px solid var(--vscode-menu-border, var(--vscode-panel-border, rgba(255, 255, 255, 0.1)));
      border-radius: 8px;
      overflow: hidden;
      margin: 6px 8px;
    }

    .model-picker-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 8px 12px 6px;
      font-size: 11.5px;
      font-weight: 500;
      color: var(--vscode-descriptionForeground);
    }

    .model-picker-header-actions {
      display: flex;
      align-items: center;
      gap: 2px;
    }

    .model-icon-btn {
      background: transparent;
      border: none;
      color: var(--vscode-descriptionForeground);
      width: 22px;
      height: 22px;
      border-radius: 4px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 13px;
    }

    .model-icon-btn:hover {
      background-color: var(--vscode-list-hoverBackground, rgba(255, 255, 255, 0.08));
      color: var(--vscode-foreground);
    }

    .model-picker-list {
      display: flex;
      flex-direction: column;
      padding: 2px 6px 6px;
      gap: 1px;
      max-height: 350px;
      overflow-y: auto;
    }

    .model-row {
      width: 100%;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 6px 8px;
      border-radius: 5px;
      border: none;
      background: transparent;
      color: var(--vscode-foreground);
      cursor: pointer;
      text-align: left;
      font-size: 12px;
    }

    .model-row:hover:not(:disabled) {
      background-color: var(--vscode-list-hoverBackground, rgba(255, 255, 255, 0.06));
    }

    .model-row.active {
      background-color: var(--vscode-list-inactiveSelectionBackground, rgba(255, 255, 255, 0.08));
    }

    .model-row:disabled {
      opacity: 0.55;
      cursor: wait;
    }

    .model-row-left {
      display: flex;
      align-items: center;
      gap: 8px;
      min-width: 0;
      flex: 1;
    }

    .provider-glyph {
      width: 14px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 11px;
      color: var(--vscode-descriptionForeground);
      flex-shrink: 0;
    }

    .model-row.active .provider-glyph {
      color: var(--vscode-foreground);
    }

    .model-row-main {
      display: flex;
      align-items: baseline;
      gap: 6px;
      min-width: 0;
      flex-wrap: nowrap;
      overflow: hidden;
    }

    .model-row-title {
      font-weight: 500;
      color: var(--vscode-foreground);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .model-row.active .model-row-title {
      font-weight: 600;
    }

    .model-row-sub {
      font-size: 11px;
      color: var(--vscode-descriptionForeground);
      white-space: nowrap;
    }

    .model-tag {
      font-size: 10px;
      padding: 0 5px;
      border-radius: 999px;
      border: 1px solid var(--vscode-panel-border, rgba(255, 255, 255, 0.14));
      color: var(--vscode-descriptionForeground);
      background: transparent;
      white-space: nowrap;
    }

    .model-tag.need-key {
      opacity: 0.75;
    }

    .model-row-right {
      flex-shrink: 0;
      font-size: 12px;
      color: var(--vscode-descriptionForeground);
      display: inline-flex;
      align-items: center;
    }

    .model-row.active .model-row-right {
      color: var(--vscode-foreground);
      font-weight: 600;
    }

    .model-picker-divider {
      height: 1px;
      background-color: var(--vscode-panel-border, rgba(255, 255, 255, 0.08));
      margin: 2px 0;
    }

    .model-picker-footer-row {
      width: 100%;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 8px 12px;
      border: none;
      background: transparent;
      color: var(--vscode-foreground);
      font-size: 11.5px;
      cursor: pointer;
      text-align: left;
    }

    .model-picker-footer-row:hover {
      background-color: var(--vscode-list-hoverBackground, rgba(255, 255, 255, 0.06));
    }

    .model-picker-status-strip {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 7px 12px;
      border-top: 1px solid var(--vscode-panel-border, rgba(255, 255, 255, 0.08));
      font-size: 10.5px;
      color: var(--vscode-descriptionForeground);
    }

    .model-picker-status-title {
      font-weight: 500;
      color: var(--vscode-foreground);
      font-size: 11px;
    }

    .model-vault-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
      padding: 8px 10px 10px;
      max-height: 400px;
      overflow-y: auto;
    }

    .vault-card {
      border: 1px solid var(--vscode-panel-border, rgba(255, 255, 255, 0.1));
      border-radius: 6px;
      padding: 8px 10px;
      background-color: var(--vscode-editor-background);
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    .vault-card.focused {
      border-color: var(--vscode-focusBorder, rgba(255, 255, 255, 0.35));
    }

    .vault-card-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
    }

    .vault-card-title {
      display: flex;
      align-items: center;
      gap: 6px;
      font-weight: 600;
      font-size: 11.5px;
    }

    .vault-input-row {
      display: flex;
      gap: 5px;
      align-items: center;
    }

    .vault-input-row input {
      flex: 1;
      min-width: 0;
      padding: 4px 7px;
      border-radius: 4px;
      border: 1px solid var(--vscode-input-border, rgba(128, 128, 128, 0.35));
      background-color: var(--vscode-input-background);
      color: var(--vscode-input-foreground);
      font-size: 11.5px;
    }

    .vault-save-btn {
      padding: 4px 9px;
      border-radius: 4px;
      border: 1px solid var(--vscode-panel-border, rgba(255, 255, 255, 0.16));
      background-color: var(--vscode-button-secondaryBackground, rgba(255, 255, 255, 0.08));
      color: var(--vscode-button-secondaryForeground, var(--vscode-foreground));
      font-size: 11px;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
    }

    .vault-save-btn:hover {
      background-color: var(--vscode-button-secondaryHoverBackground, rgba(255, 255, 255, 0.14));
    }

    .vault-del-btn {
      padding: 4px 7px;
      border-radius: 4px;
      border: 1px solid var(--vscode-panel-border, rgba(255, 255, 255, 0.14));
      background: transparent;
      color: var(--vscode-descriptionForeground);
      font-size: 11px;
      cursor: pointer;
    }

    .vault-del-btn:hover {
      color: var(--vscode-errorForeground, #f85149);
    }

    .vault-guide-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 10.5px;
      color: var(--vscode-descriptionForeground);
    }

    .vault-link-btn {
      background: transparent;
      border: none;
      padding: 0;
      color: var(--vscode-descriptionForeground);
      font-size: 10.5px;
      cursor: pointer;
      text-decoration: underline;
    }

    .vault-link-btn:hover {
      color: var(--vscode-foreground);
    }

    .model-feedback-wrap {
      padding: 0 10px 4px;
    }

    .model-notice-inline {
      font-size: 11px;
      padding: 5px 8px;
      border-radius: 5px;
      background-color: var(--vscode-editor-background);
      border: 1px solid var(--vscode-panel-border, rgba(255, 255, 255, 0.14));
      color: var(--vscode-foreground);
    }

    .model-error-inline {
      font-size: 11px;
      padding: 5px 8px;
      border-radius: 5px;
      background-color: rgba(248, 81, 73, 0.08);
      border: 1px solid rgba(248, 81, 73, 0.35);
      color: var(--vscode-errorForeground, #f85149);
    }

    .model-quick-pill {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 10.5px;
      border: 1px solid var(--vscode-panel-border, rgba(128, 128, 128, 0.35));
      background-color: transparent;
      color: var(--vscode-foreground);
      cursor: pointer;
      max-width: 190px;
    }

    .model-quick-pill:hover {
      background-color: var(--vscode-list-hoverBackground, rgba(255, 255, 255, 0.06));
    }

    .model-quick-pill-name {
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    .custom-model-details {
      border: 1px solid var(--vscode-panel-border, rgba(255, 255, 255, 0.1));
      border-radius: 6px;
      padding: 6px 8px;
      font-size: 11px;
    }

    .custom-model-details summary {
      cursor: pointer;
      color: var(--vscode-descriptionForeground);
      font-weight: 500;
    }

    .custom-model-grid {
      display: flex;
      flex-direction: column;
      gap: 6px;
      margin-top: 8px;
    }

    .custom-model-grid input,
    .custom-model-grid select {
      width: 100%;
      padding: 4px 7px;
      border-radius: 4px;
      border: 1px solid var(--vscode-input-border, rgba(128, 128, 128, 0.35));
      background-color: var(--vscode-input-background);
      color: var(--vscode-input-foreground);
      font-size: 11.5px;
    }
  </style>
</head>
<body>
  <div class="app">
    <header class="header">
      <div class="status-group">
        <button
          id="statusBadge"
          type="button"
          class="status-badge ${initialBadgeClass}"
          title="Nhấn để kiểm tra lại kết nối"
        >
          <span class="status-dot"></span>
          <span id="statusText">${initialBadgeText}</span>
        </button>
      </div>
      <div class="header-actions">
        <button id="modelBtn" type="button" class="btn-secondary" title="Chọn mô hình AI & nhập API Key (tự lưu vào .env)">
          AI Model
        </button>
        <button id="docsBtn" type="button" class="btn-secondary" title="Quản lý tài liệu cá nhân / Business Rules (RAG)">
          Tài liệu
        </button>
        <button id="historyBtn" type="button" class="btn-secondary" title="Xem lịch sử phiên hội thoại">
          Lịch sử
        </button>
        <button id="newSessionBtn" type="button" class="btn-secondary" title="Bắt đầu phiên debug mới (reset session_id)">
          New Session
        </button>
      </div>
    </header>

    <div id="mockNoticeBar" class="mock-notice-bar" ${isInitialMock ? '' : 'hidden'}>
      <span>Đang chạy <strong>Mock Mode</strong> (chưa gọi Backend)</span>
      <button id="switchBackendBtn" type="button" class="mini-toggle-btn active" data-action="switch-to-backend">
        Kết nối Backend thật
      </button>
    </div>

    <section id="contextBar" class="context-bar" aria-live="polite"></section>

    <section id="modelPanel" class="history-panel" hidden>
      <div class="model-picker-shell">
        <div id="modelPickerView">
          <div class="model-picker-header">
            <span>Model</span>
            <div class="model-picker-header-actions">
              <button id="modelRefreshBtn" type="button" class="model-icon-btn" title="Làm mới trạng thái mô hình">&#8635;</button>
              <button id="modelCloseBtn" type="button" class="model-icon-btn" title="Đóng">&times;</button>
            </div>
          </div>
          <div id="modelFeedback" class="model-feedback-wrap"></div>
          <div id="modelPickerList" class="model-picker-list"></div>
          <div class="model-picker-divider"></div>
          <button id="openKeyVaultBtn" type="button" class="model-picker-footer-row">
            <span id="openKeyVaultLabel">&#128273; Quản lý API Keys &amp; Dự phòng</span>
            <span>&rsaquo;</span>
          </button>
          <div class="model-picker-status-strip">
            <div>
              <div class="model-picker-status-title">Auto-Fallback Free Tier</div>
              <div id="fallbackStatusDesc">Tự chuyển model dự phòng khi gặp HTTP 429</div>
            </div>
            <span id="fallbackCountBadge" class="model-tag has-key">Bật</span>
          </div>
        </div>

        <div id="modelVaultView" hidden>
          <div class="model-picker-header">
            <button id="vaultBackBtn" type="button" class="btn-secondary">&larr; Danh sách Model</button>
            <div class="model-picker-header-actions">
              <button id="modelVaultCloseBtn" type="button" class="model-icon-btn" title="Đóng">&times;</button>
            </div>
          </div>
          <div id="modelVaultFeedback" class="model-feedback-wrap"></div>
          <div id="modelVaultList" class="model-vault-list"></div>
        </div>
      </div>
    </section>

    <section id="docsPanel" class="history-panel" hidden>
      <div class="history-header">
        <span class="history-title">Tài liệu cá nhân (Business RAG)</span>
        <div class="header-actions">
          <button id="docsUploadBtn" type="button" class="btn-secondary">+ Tải lên</button>
          <button id="docsSyncBtn" type="button" class="btn-secondary" title="Tự quét & nạp tài liệu .md/.txt/.pdf/.docx trong Workspace">Đồng bộ WS</button>
          <button id="docsAuditBtn" type="button" class="btn-secondary" title="Đối chiếu toàn bộ file code hiện tại với tài liệu Spec đã chọn">Quét Spec</button>
          <button id="docsRefreshBtn" type="button" class="btn-secondary">Làm mới</button>
          <button id="docsCloseBtn" type="button" class="btn-secondary">Đóng</button>
        </div>
      </div>
      <div class="docs-mode-bar" role="group" aria-label="Lọc theo dự án">
        <button id="docsFilterAllBtn" type="button" class="mode-btn active" data-project-filter="all">Tất cả dự án</button>
        <button id="docsFilterProjectBtn" type="button" class="mode-btn" data-project-filter="current">Chỉ dự án này</button>
      </div>
      <div class="docs-mode-bar" role="group" aria-label="Chế độ phân tích tài liệu">
        <button type="button" class="mode-btn active" data-mode="AUTO">Tự động</button>
        <button type="button" class="mode-btn" data-mode="STANDARD">Code thường</button>
        <button type="button" class="mode-btn" data-mode="BUSINESS_DOCS">Theo Tài liệu</button>
      </div>
      <div id="docsModeHint" class="docs-hint"></div>
      <div id="docsContent" class="history-list"></div>
    </section>

    <section id="historyPanel" class="history-panel" hidden>
      <div class="history-header">
        <span class="history-title">Lịch sử phiên hội thoại</span>
        <div class="header-actions">
          <button id="historyRefreshBtn" type="button" class="btn-secondary">Làm mới</button>
          <button id="historyCloseBtn" type="button" class="btn-secondary">Đóng</button>
        </div>
      </div>
      <div id="historyContent" class="history-list"></div>
    </section>

    <main id="chatThread" class="chat-thread"></main>

    <footer class="composer">
      <div class="composer-strip">
        <div class="mode-summary-row">
          <button id="modeSummaryBtn" type="button" class="mode-pill-btn" title="Nhấn để chọn chế độ phân tích & tài liệu Business">
            Chế độ: Tự động
          </button>
          <button id="modelQuickBtn" type="button" class="model-quick-pill" title="Chuyển nhanh mô hình AI">
            <span id="modelQuickGlyph" class="provider-glyph gemini">&#10022;</span>
            <span id="modelQuickName" class="model-quick-pill-name">AI Model</span>
            <span>&#9662;</span>
          </button>
        </div>
        <div id="terminalCaptureBar" class="terminal-capture-bar" hidden></div>
      </div>
      <div class="level-selector" role="group" aria-label="Cấp độ sư phạm">
        <button type="button" class="level-btn active" data-level="BASIC_HINT">
          Level 1<br />Gợi ý
        </button>
        <button type="button" class="level-btn" data-level="DETAILED_EXPLANATION">
          Level 2<br />Giải thích
        </button>
        <button type="button" class="level-btn" data-level="SOLUTION">
          Level 3<br />Giải pháp
        </button>
      </div>
      <div id="levelCaption" class="level-caption">
        Level 1: Gợi ý cơ bản (không đưa sẵn code sửa)
      </div>
      <div class="input-row">
        <textarea
          id="messageInput"
          placeholder="Hỏi AI Coding Mentor hoặc dán trực tiếp lỗi Terminal / Traceback vào đây... (Enter gửi, Shift+Enter xuống dòng)"
        ></textarea>
        <button id="sendBtn" type="button" class="send-btn">Send</button>
      </div>
    </footer>
  </div>

  <script nonce="${nonce}">
    (function () {
      const vscode = acquireVsCodeApi();

      const statusBadge = document.getElementById('statusBadge');
      const statusText = document.getElementById('statusText');
      const mockNoticeBar = document.getElementById('mockNoticeBar');
      const switchBackendBtn = document.getElementById('switchBackendBtn');
      const modelBtn = document.getElementById('modelBtn');
      const modelQuickBtn = document.getElementById('modelQuickBtn');
      const modelQuickGlyph = document.getElementById('modelQuickGlyph');
      const modelQuickName = document.getElementById('modelQuickName');
      const modelPanel = document.getElementById('modelPanel');
      const modelPickerView = document.getElementById('modelPickerView');
      const modelVaultView = document.getElementById('modelVaultView');
      const modelRefreshBtn = document.getElementById('modelRefreshBtn');
      const modelCloseBtn = document.getElementById('modelCloseBtn');
      const modelVaultCloseBtn = document.getElementById('modelVaultCloseBtn');
      const modelPickerList = document.getElementById('modelPickerList');
      const modelVaultList = document.getElementById('modelVaultList');
      const openKeyVaultBtn = document.getElementById('openKeyVaultBtn');
      const openKeyVaultLabel = document.getElementById('openKeyVaultLabel');
      const vaultBackBtn = document.getElementById('vaultBackBtn');
      const fallbackStatusDesc = document.getElementById('fallbackStatusDesc');
      const fallbackCountBadge = document.getElementById('fallbackCountBadge');
      const modelFeedback = document.getElementById('modelFeedback');
      const modelVaultFeedback = document.getElementById('modelVaultFeedback');
      const docsBtn = document.getElementById('docsBtn');
      const historyBtn = document.getElementById('historyBtn');
      const newSessionBtn = document.getElementById('newSessionBtn');
      const contextBar = document.getElementById('contextBar');
      const docsPanel = document.getElementById('docsPanel');
      const docsContent = document.getElementById('docsContent');
      const docsModeHint = document.getElementById('docsModeHint');
      const docsUploadBtn = document.getElementById('docsUploadBtn');
      const docsSyncBtn = document.getElementById('docsSyncBtn');
      const docsAuditBtn = document.getElementById('docsAuditBtn');
      const docsFilterAllBtn = document.getElementById('docsFilterAllBtn');
      const docsFilterProjectBtn = document.getElementById('docsFilterProjectBtn');
      const docsRefreshBtn = document.getElementById('docsRefreshBtn');
      const docsCloseBtn = document.getElementById('docsCloseBtn');
      const docsModeButtons = Array.from(document.querySelectorAll('.mode-btn'));
      const modeSummaryBtn = document.getElementById('modeSummaryBtn');
      const terminalCaptureBar = document.getElementById('terminalCaptureBar');
      const historyPanel = document.getElementById('historyPanel');
      const historyContent = document.getElementById('historyContent');
      const historyRefreshBtn = document.getElementById('historyRefreshBtn');
      const historyCloseBtn = document.getElementById('historyCloseBtn');
      const chatThread = document.getElementById('chatThread');
      const messageInput = document.getElementById('messageInput');
      const sendBtn = document.getElementById('sendBtn');
      const levelCaption = document.getElementById('levelCaption');
      const levelButtons = Array.from(document.querySelectorAll('.level-btn'));

      const LEVEL_LABELS = {
        BASIC_HINT: 'Level 1: Gợi ý cơ bản',
        DETAILED_EXPLANATION: 'Level 2: Giải thích chi tiết',
        SOLUTION: 'Level 3: Đề xuất giải pháp'
      };

      const LEVEL_DESCRIPTIONS = {
        BASIC_HINT: 'Level 1: Gợi ý cơ bản (câu hỏi dẫn dắt tự debug)',
        DETAILED_EXPLANATION: 'Level 2: Giải thích chi tiết nguyên nhân kỹ thuật & tài liệu',
        SOLUTION: 'Level 3: Đề xuất giải pháp & Code Preview'
      };

      let state = {
        sessionId: null,
        messages: [],
        isLoading: false,
        loadingPhase: '',
        selectedLevel: 'BASIC_HINT',
        includeTerminal: false,
        analysisMode: 'AUTO',
        selectedDocumentIds: [],
        readyDocsCount: 0,
        terminalCapture: null,
        attachCapturedTerminal: false,
        health: ${initialHealthJson},
        context: null
      };

      let modelOpen = false;
      let modelSubView = 'picker'; // 'picker' | 'vault'
      let modelState = {
        config: null,
        keyVault: {
          gemini: { has_key: false, preview: '' },
          groq: { has_key: false, preview: '' },
          openrouter: { has_key: false, preview: '' }
        },
        needApiKeyFor: null,
        pendingModel: null,
        saving: false,
        error: null,
        notice: null
      };

      const PROVIDER_META = {
        gemini: {
          label: 'Google Gemini',
          glyph: '&#10022;',
          glyphClass: 'gemini',
          provider: 'openai_compatible',
          baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai',
          placeholder: 'AIzaSy...',
          guideUrl: 'https://aistudio.google.com/apikey',
          guideText: 'Lấy key miễn phí tại Google AI Studio ↗'
        },
        groq: {
          label: 'Groq',
          glyph: '&#9889;',
          glyphClass: 'groq',
          provider: 'openai_compatible',
          baseUrl: 'https://api.groq.com/openai/v1',
          placeholder: 'gsk_...',
          guideUrl: 'https://console.groq.com/keys',
          guideText: 'Lấy key miễn phí tại Groq Console ↗'
        },
        openrouter: {
          label: 'OpenRouter',
          glyph: '&#9672;',
          glyphClass: 'openrouter',
          provider: 'openai_compatible',
          baseUrl: 'https://openrouter.ai/api/v1',
          placeholder: 'sk-or-v1-...',
          guideUrl: 'https://openrouter.ai/keys',
          guideText: 'Lấy key miễn phí tại OpenRouter ↗'
        },
        ollama: {
          label: 'Ollama Local',
          glyph: '&#11041;',
          glyphClass: 'ollama',
          provider: 'ollama',
          baseUrl: 'http://host.docker.internal:11434',
          placeholder: '',
          guideUrl: 'https://ollama.com/download',
          guideText: 'Tải Ollama miễn phí ↗'
        }
      };

      const MODEL_CATALOG = [
        { vaultId: 'gemini', provider: 'openai_compatible', baseUrl: PROVIDER_META.gemini.baseUrl, model: 'gemini-3.5-flash-lite', title: 'Gemini 3.5 Flash Lite', sub: 'Free', badge: '', badgeClass: '' },
        { vaultId: 'gemini', provider: 'openai_compatible', baseUrl: PROVIDER_META.gemini.baseUrl, model: 'gemini-3.5-flash', title: 'Gemini 3.5 Flash', sub: 'Free', badge: '', badgeClass: '' },
        { vaultId: 'gemini', provider: 'openai_compatible', baseUrl: PROVIDER_META.gemini.baseUrl, model: 'gemini-3-flash-preview', title: 'Gemini 3 Flash', sub: 'Preview', badge: '', badgeClass: '' },
        { vaultId: 'groq', provider: 'openai_compatible', baseUrl: PROVIDER_META.groq.baseUrl, model: 'qwen/qwen3.8-27b', title: 'Qwen 3.8 27B', sub: 'Groq', badge: '', badgeClass: '' },
        { vaultId: 'groq', provider: 'openai_compatible', baseUrl: PROVIDER_META.groq.baseUrl, model: 'openai/gpt-oss-120b', title: 'GPT-OSS 120B', sub: 'Groq', badge: '', badgeClass: '' },
        { vaultId: 'groq', provider: 'openai_compatible', baseUrl: PROVIDER_META.groq.baseUrl, model: 'openai/gpt-oss-20b', title: 'GPT-OSS 20B', sub: 'Groq', badge: '', badgeClass: '' },
        { vaultId: 'openrouter', provider: 'openai_compatible', baseUrl: PROVIDER_META.openrouter.baseUrl, model: 'openrouter/free', title: 'OpenRouter Free', sub: 'Auto', badge: '', badgeClass: '' },
        { vaultId: 'openrouter', provider: 'openai_compatible', baseUrl: PROVIDER_META.openrouter.baseUrl, model: 'google/gemma-4-31b-it:free', title: 'Gemma 4 31B', sub: 'OpenRouter', badge: '', badgeClass: '' },
        { vaultId: 'openrouter', provider: 'openai_compatible', baseUrl: PROVIDER_META.openrouter.baseUrl, model: 'z-ai/glm-5.3:free', title: 'GLM 5.3', sub: 'OpenRouter', badge: '', badgeClass: '' },
        { vaultId: 'ollama', provider: 'ollama', baseUrl: PROVIDER_META.ollama.baseUrl, model: 'qwen2.5-coder:3b', title: 'Qwen2.5 Coder 3B', sub: 'Local', badge: '', badgeClass: '' },
        { vaultId: 'ollama', provider: 'ollama', baseUrl: PROVIDER_META.ollama.baseUrl, model: 'qwen2.5-coder:7b', title: 'Qwen2.5 Coder 7B', sub: 'Local', badge: '', badgeClass: '' }
      ];

      function detectPresetKey(cfg) {
        if (!cfg) { return 'gemini'; }
        if (cfg.provider === 'ollama') { return 'ollama'; }
        const url = String(cfg.base_url || '').toLowerCase();
        if (url.includes('groq.com')) { return 'groq'; }
        if (url.includes('openrouter.ai')) { return 'openrouter'; }
        return 'gemini';
      }

      function renderQuickModelPill() {
        if (!modelQuickName || !modelQuickGlyph) { return; }
        const cfg = modelState.config;
        const pKey = detectPresetKey(cfg);
        const meta = PROVIDER_META[pKey] || PROVIDER_META.gemini;
        modelQuickGlyph.className = 'provider-glyph ' + meta.glyphClass;
        modelQuickGlyph.innerHTML = meta.glyph;
        if (cfg && cfg.model) {
          const matched = MODEL_CATALOG.find(function (m) { return m.model === cfg.model; });
          modelQuickName.textContent = matched ? matched.title : cfg.model;
        } else {
          modelQuickName.textContent = 'Chọn Model';
        }
      }

      function renderModelFeedbackHtml() {
        let fb = '';
        if (modelState.error) {
          fb += '<div class="model-error-inline">' + escapeHtml(modelState.error) + '</div>';
        }
        if (modelState.notice) {
          fb += '<div class="model-notice-inline">' + escapeHtml(modelState.notice) + '</div>';
        }
        return fb;
      }

      function renderModelPickerList() {
        if (!modelPickerList) { return; }
        const activeModel = modelState.config ? modelState.config.model : '';
        const activeProviderKey = detectPresetKey(modelState.config);
        const kv = modelState.keyVault || {};

        modelPickerList.innerHTML = MODEL_CATALOG.map(function (item, idx) {
          const meta = PROVIDER_META[item.vaultId] || PROVIDER_META.gemini;
          const isActive =
            Boolean(activeModel) &&
            item.model === activeModel &&
            item.vaultId === activeProviderKey;
          const needsKey = item.vaultId !== 'ollama';
          const hasSavedKey = !needsKey || Boolean(kv[item.vaultId] && kv[item.vaultId].has_key);
          const badgeHtml = item.badge
            ? '<span class="model-tag ' + escapeHtml(item.badgeClass) + '">' + escapeHtml(item.badge) + '</span>'
            : '';
          const keyBadgeHtml = needsKey && !hasSavedKey
            ? '<span class="model-tag need-key">Cần Key</span>'
            : '';
          return (
            '<button type="button" class="model-row' + (isActive ? ' active' : '') + '" data-model-index="' + idx + '"' + (modelState.saving ? ' disabled' : '') + '>' +
              '<span class="model-row-left">' +
                '<span class="provider-glyph ' + meta.glyphClass + '">' + meta.glyph + '</span>' +
                '<span class="model-row-main">' +
                  '<span class="model-row-title">' + escapeHtml(item.title) + '</span>' +
                  '<span class="model-row-sub">' + escapeHtml(item.sub) + '</span>' +
                  badgeHtml +
                  keyBadgeHtml +
                '</span>' +
              '</span>' +
              '<span class="model-row-right">' + (isActive ? '&#10003;' : '&rsaquo;') + '</span>' +
            '</button>'
          );
        }).join('');

        const savedCount = ['gemini', 'groq', 'openrouter'].filter(function (k) {
          return Boolean(kv[k] && kv[k].has_key);
        }).length;
        if (openKeyVaultLabel) {
          openKeyVaultLabel.innerHTML = 'Quản lý API Keys <span class="model-row-sub">(' + savedCount + '/3)</span>';
        }
        const fbCount = modelState.config && typeof modelState.config.fallback_count === 'number'
          ? modelState.config.fallback_count
          : savedCount;
        if (fallbackStatusDesc) {
          fallbackStatusDesc.textContent = fbCount > 0
            ? 'Tự đổi qua ' + fbCount + ' nguồn dự phòng nếu gặp 429'
            : 'Tự đổi model cùng hãng hoặc Ollama khi gặp 429';
        }
        if (fallbackCountBadge) {
          fallbackCountBadge.textContent = modelState.saving ? 'Đang đổi...' : 'Bật';
        }
      }

      function renderModelVaultList() {
        if (!modelVaultList) { return; }
        const kv = modelState.keyVault || {};
        const focusId = modelState.needApiKeyFor || '';
        const pending = modelState.pendingModel;

        const cardsHtml = ['gemini', 'groq', 'openrouter'].map(function (id) {
          const meta = PROVIDER_META[id];
          const info = kv[id] || { has_key: false, preview: '' };
          const isFocused = focusId === id;
          const statusTag = info.has_key
            ? '<span class="model-tag has-key">Đã lưu: ' + escapeHtml(info.preview || '****') + '</span>'
            : '<span class="model-tag need-key">Chưa có key</span>';
          const saveLabel = isFocused && pending
            ? 'Lưu & Bật ' + pending.model.split('/').pop()
            : 'Lưu Key';
          return (
            '<div class="vault-card' + (isFocused ? ' focused' : '') + '" data-vault-provider="' + id + '">' +
              '<div class="vault-card-head">' +
                '<span class="vault-card-title"><span class="provider-glyph ' + meta.glyphClass + '">' + meta.glyph + '</span> ' + escapeHtml(meta.label) + '</span>' +
                statusTag +
              '</div>' +
              '<div class="vault-input-row">' +
                '<input type="password" data-vault-input="' + id + '" placeholder="' + escapeHtml(info.has_key ? 'Dán key mới để thay thế...' : 'Dán API Key (' + meta.placeholder + ')') + '" />' +
                '<button type="button" class="vault-save-btn" data-vault-save="' + id + '"' + (modelState.saving ? ' disabled' : '') + '>' + escapeHtml(saveLabel) + '</button>' +
                (info.has_key ? '<button type="button" class="vault-del-btn" data-vault-delete="' + id + '" title="Xóa key đã lưu">Xóa</button>' : '') +
              '</div>' +
              '<div class="vault-guide-row">' +
                '<span>Lưu an toàn trong VS Code SecretStorage</span>' +
                '<button type="button" class="vault-link-btn" data-guide-url="' + escapeHtml(meta.guideUrl) + '">' + escapeHtml(meta.guideText) + '</button>' +
              '</div>' +
            '</div>'
          );
        }).join('');

        const customHtml =
          '<details class="custom-model-details">' +
            '<summary>Cấu hình nâng cao / Model tùy chỉnh</summary>' +
            '<div class="custom-model-grid">' +
              '<select id="customProviderSelect">' +
                '<option value="openai_compatible">OpenAI-compatible (Cloud / GPU)</option>' +
                '<option value="ollama">Ollama Local</option>' +
              '</select>' +
              '<input id="customBaseUrlInput" type="text" placeholder="Base URL (vd: https://api.groq.com/openai/v1)" value="' + escapeHtml((modelState.config && modelState.config.base_url) || '') + '" />' +
              '<input id="customModelNameInput" type="text" placeholder="Tên model (vd: gemini-3.5-flash-lite)" value="' + escapeHtml((modelState.config && modelState.config.model) || '') + '" />' +
              '<input id="customApiKeyInput" type="password" placeholder="API Key (để trống nếu dùng key đã lưu)" />' +
              '<button type="button" id="customModelSaveBtn" class="vault-save-btn">Lưu &amp; Kích hoạt cấu hình tùy chỉnh</button>' +
            '</div>' +
          '</details>';

        modelVaultList.innerHTML = cardsHtml + customHtml;
      }

      function renderModelPanel() {
        renderQuickModelPill();
        modelPanel.hidden = !modelOpen;
        if (modelBtn) {
          modelBtn.classList.toggle('active-toggle', modelOpen);
        }
        if (modelOpen) {
          docsPanel.hidden = true;
          historyPanel.hidden = true;
          chatThread.hidden = true;
        } else {
          docsPanel.hidden = !docsOpen;
          historyPanel.hidden = docsOpen || !historyOpen;
          chatThread.hidden = docsOpen || historyOpen;
        }
        if (modelPickerView && modelVaultView) {
          modelPickerView.hidden = modelSubView !== 'picker';
          modelVaultView.hidden = modelSubView !== 'vault';
        }
        const fbHtml = renderModelFeedbackHtml();
        if (modelFeedback) { modelFeedback.innerHTML = fbHtml; }
        if (modelVaultFeedback) { modelVaultFeedback.innerHTML = fbHtml; }
        renderModelPickerList();
        if (modelSubView === 'vault') {
          renderModelVaultList();
        }
      }

      let docsOpen = false;
      let docsState = {
        documents: [],
        selectedIds: [],
        analysisMode: 'AUTO',
        projectName: null,
        projectOnly: false,
        loading: false,
        error: null
      };

      let historyOpen = false;
      let historyState = {
        sessions: [],
        loading: false,
        error: null,
        activeSessionId: null
      };

      const MODE_HINTS = {
        AUTO: 'Tự động: Gửi code thường khi không chọn tài liệu; nếu đã tích chọn tài liệu bên dưới hoặc câu hỏi nhắc đến nghiệp vụ/tài liệu, Backend sẽ kiểm tra trước và bật Business Docs.',
        STANDARD: 'Code thường: Chỉ kiểm tra cú pháp, runtime & lỗi kỹ thuật từ AST/Log (bỏ qua tài liệu cá nhân để tiết kiệm token).',
        BUSINESS_DOCS: 'Theo Tài liệu (Business): Bắt buộc đối chiếu code với các tài liệu cá nhân đã chọn. Nếu chưa có tài liệu hợp lệ, Backend chặn ngay trước khi gọi AI.'
      };

      function escapeHtml(str) {
        return String(str)
          .replace(/&/g, '&amp;')
          .replace(/</g, '&lt;')
          .replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;')
          .replace(/'/g, '&#39;');
      }

      function renderInlineMarkdown(escapedLine) {
        const inlineCodes = [];
        let result = escapedLine.replace(/\`([^\`]+)\`/g, function (_, code) {
          const idx = inlineCodes.length;
          inlineCodes.push('<code class="inline-code">' + code + '</code>');
          return '@@INLINE_CODE_' + idx + '@@';
        });

        result = result.replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>');
        result = result.replace(/\\*([^*\\n]+)\\*/g, '<em>$1</em>');

        result = result.replace(/@@INLINE_CODE_(\\d+)@@/g, function (_, idx) {
          return inlineCodes[Number(idx)] || '';
        });
        return result;
      }

      function renderTextBlock(rawText) {
        const escaped = escapeHtml(rawText);
        const lines = escaped.split(/\\r?\\n/);
        let html = '';
        let listTag = null;
        let paragraphLines = [];

        function flushParagraph() {
          if (paragraphLines.length > 0) {
            html += '<p>' + paragraphLines.map(renderInlineMarkdown).join('<br />') + '</p>';
            paragraphLines = [];
          }
        }

        function closeList() {
          if (listTag) {
            html += '</' + listTag + '>';
            listTag = null;
          }
        }

        for (const line of lines) {
          const trimmed = line.trim();
          const headingMatch = trimmed.match(/^(#{1,3})\\s+(.*)$/);
          const ulMatch = trimmed.match(/^[-*]\\s+(.*)$/);
          const olMatch = trimmed.match(/^\\d+\\.\\s+(.*)$/);

          if (headingMatch) {
            flushParagraph();
            closeList();
            const level = headingMatch[1].length;
            html += '<h' + level + '>' + renderInlineMarkdown(headingMatch[2]) + '</h' + level + '>';
          } else if (ulMatch) {
            flushParagraph();
            if (listTag !== 'ul') {
              closeList();
              html += '<ul>';
              listTag = 'ul';
            }
            html += '<li>' + renderInlineMarkdown(ulMatch[1]) + '</li>';
          } else if (olMatch) {
            flushParagraph();
            if (listTag !== 'ol') {
              closeList();
              html += '<ol>';
              listTag = 'ol';
            }
            html += '<li>' + renderInlineMarkdown(olMatch[1]) + '</li>';
          } else if (trimmed === '') {
            flushParagraph();
            closeList();
          } else {
            closeList();
            paragraphLines.push(line);
          }
        }

        flushParagraph();
        closeList();
        return html;
      }

      function renderMarkdown(markdownText) {
        const text = String(markdownText || '');
        const fenceRegex = /\`\`\`([a-zA-Z0-9_-]*)[ \\t]*\\r?\\n([\\s\\S]*?)\`\`\`/g;
        let lastIndex = 0;
        let html = '';
        let match;

        while ((match = fenceRegex.exec(text)) !== null) {
          if (match.index > lastIndex) {
            html += renderTextBlock(text.slice(lastIndex, match.index));
          }
          const lang = escapeHtml(match[1] || 'code');
          const codeBody = escapeHtml(match[2].replace(/\\r?\\n$/, ''));
          html +=
            '<div class="code-card">' +
              '<div class="code-card-header">' +
                '<span>' + lang + '</span>' +
                '<button type="button" class="copy-btn" data-copy-target="code">Sao chép</button>' +
              '</div>' +
              '<pre><code>' + codeBody + '</code></pre>' +
            '</div>';
          lastIndex = fenceRegex.lastIndex;
        }

        if (lastIndex < text.length) {
          html += renderTextBlock(text.slice(lastIndex));
        }

        return html || '<p></p>';
      }

      function renderHealth() {
        const health = state.health || { mode: 'backend', status: 'checking', online: false };
        statusBadge.classList.remove('mock', 'checking', 'healthy', 'degraded', 'unhealthy');

        if (health.mode === 'mock' || health.status === 'mock') {
          statusBadge.classList.add('mock');
          statusText.textContent = 'MOCK MODE';
          statusBadge.title = 'Đang chạy Mock Mode cục bộ (nhấn để chuyển sang Backend thật hoặc làm mới)';
          if (mockNoticeBar) {
            mockNoticeBar.hidden = false;
          }
          return;
        }

        if (mockNoticeBar) {
          mockNoticeBar.hidden = true;
        }

        if (health.status === 'checking') {
          statusBadge.classList.add('checking');
          statusText.textContent = 'Đang kết nối...';
          statusBadge.title = 'Đang kiểm tra kết nối tới Backend...';
          return;
        }

        if (health.status === 'healthy' || (health.online && health.status !== 'degraded')) {
          statusBadge.classList.add('healthy');
          statusText.textContent = 'Sẵn sàng';
          statusBadge.title =
            'Backend Sẵn sàng tại ' + (health.backendUrl || 'http://localhost:8000') +
            (health.version ? ' (v' + health.version + ')' : '') +
            ' — nhấn để kiểm tra lại';
          return;
        }

        if (health.status === 'degraded') {
          const downList = Array.isArray(health.downComponents) && health.downComponents.length > 0
            ? health.downComponents.join(', ')
            : (health.detail || 'suy giảm');
          statusBadge.classList.add('degraded');
          statusText.textContent = 'Cảnh báo: ' + downList;
          statusBadge.title =
            'Backend đang ở trạng thái degraded (' + downList + ' đang ngắt). Nhấn để kiểm tra lại.';
          return;
        }

        statusBadge.classList.add('unhealthy');
        statusText.textContent = 'Backend Offline';
        statusBadge.title =
          'Backend Offline tại ' + (health.backendUrl || 'http://localhost:8000') +
          '. Vui lòng kiểm tra server đang chạy tại cổng :8000' +
          (health.detail ? ' (' + health.detail + ')' : '') +
          ' — nhấn để thử lại';
      }

      function renderContext() {
        const ctx = state.context;
        if (!ctx) {
          contextBar.innerHTML =
            '<div class="context-empty">Chưa có file nào đang mở trong Editor. Hãy mở một file mã nguồn để bắt đầu debug.</div>';
          return;
        }

        const errorClass = ctx.error_count > 0 ? 'has-errors' : 'no-errors';
        const scopeLabel = ctx.scope_mode + ' (' + ctx.start_line + '–' + ctx.end_line + ')';

        contextBar.innerHTML =
          '<div class="context-row">' +
            '<span class="context-file" title="' + escapeHtml(ctx.relative_path) + '">' +
              escapeHtml(ctx.relative_path) +
            '</span>' +
          '</div>' +
          '<div class="context-meta">' +
            '<span class="pill">' + escapeHtml(scopeLabel) + '</span>' +
            '<span class="pill">' + escapeHtml(ctx.language) + '</span>' +
            '<span class="pill">v' + (ctx.document_version ?? 1) + '</span>' +
            '<span class="pill ' + errorClass + '">' + ctx.error_count + ' Error(s)</span>' +
          '</div>';
      }

      function renderDocsPanel() {
        const currentMode = state.analysisMode || 'AUTO';
        const selectedCount = Array.isArray(state.selectedDocumentIds) ? state.selectedDocumentIds.length : 0;
        const readyCount = Number(state.readyDocsCount || 0);
        const docsLabelCount = selectedCount > 0 ? selectedCount : readyCount;
        docsBtn.textContent = docsLabelCount > 0 ? 'Tài liệu (' + docsLabelCount + ')' : 'Tài liệu';
        docsBtn.classList.toggle('active-toggle', docsOpen);

        docsPanel.hidden = !docsOpen || modelOpen;
        historyPanel.hidden = modelOpen || docsOpen || !historyOpen;
        chatThread.hidden = modelOpen || docsOpen || historyOpen;
        historyBtn.classList.toggle('active-toggle', !docsOpen && historyOpen);

        for (const btn of docsModeButtons) {
          btn.classList.toggle('active', btn.getAttribute('data-mode') === currentMode);
          btn.disabled = state.isLoading;
        }
        docsModeHint.textContent = MODE_HINTS[currentMode] || MODE_HINTS.AUTO;
        if (docsFilterAllBtn && docsFilterProjectBtn) {
          docsFilterAllBtn.classList.toggle('active', !docsState.projectOnly);
          docsFilterProjectBtn.classList.toggle('active', Boolean(docsState.projectOnly));
          docsFilterProjectBtn.textContent = docsState.projectName
            ? 'Dự án: ' + docsState.projectName
            : 'Chỉ dự án này';
          docsFilterProjectBtn.disabled = !docsState.projectName;
        }
        if (docsAuditBtn) {
          docsAuditBtn.disabled = state.isLoading || readyCount === 0;
        }
        if (docsSyncBtn) {
          docsSyncBtn.disabled = docsState.loading;
        }

        if (!docsOpen) {
          return;
        }

        if (docsState.loading) {
          docsContent.innerHTML =
            '<div class="loading-indicator"><div class="loading-left"><span class="spinner"></span><span>Đang đồng bộ tài liệu RAG...</span></div></div>';
          return;
        }

        let html = '';
        if (docsState.error) {
          html +=
            '<div class="msg error"><div class="msg-body">' +
              escapeHtml(docsState.error) +
            '</div></div>';
        }

        const documents = Array.isArray(docsState.documents) ? docsState.documents : [];
        if (documents.length === 0) {
          html +=
            '<div class="empty-state">Chưa có tài liệu cá nhân nào. Nhấn <strong>+ Tải lên</strong> (.pdf, .docx, .md, .txt) để nạp quy tắc nghiệp vụ cho AI đối chiếu.</div>';
          docsContent.innerHTML = html;
          return;
        }

        const selectedSet = new Set(Array.isArray(state.selectedDocumentIds) ? state.selectedDocumentIds : []);
        for (const doc of documents) {
          const isReady = doc.status === 'SUCCESS';
          const isChecked = isReady && selectedSet.has(doc.document_id);
          const badgeClass = isReady ? 'success' : (doc.status === 'FAILED' ? 'failed' : 'processing');
          const statusLabel = isReady
            ? ('SUCCESS · ' + doc.chunk_count + ' chunks')
            : (doc.status === 'FAILED' ? 'FAILED' : 'PROCESSING');
          const sizeKb = Math.max(1, Math.round((doc.file_size_bytes || 0) / 1024));
          html +=
            '<div class="doc-item' + (isChecked ? ' selected' : '') + '">' +
              '<label class="doc-select-label">' +
                '<input type="checkbox" data-action="toggle-doc" data-doc-id="' + escapeHtml(doc.document_id) + '"' +
                  (isChecked ? ' checked' : '') + (isReady ? '' : ' disabled') + ' />' +
                '<div class="history-item-main">' +
                  '<div class="history-item-title" title="' + escapeHtml(doc.file_name) + '">' +
                    escapeHtml(doc.file_name) +
                    '<span class="doc-status-badge ' + badgeClass + '">' + escapeHtml(statusLabel) + '</span>' +
                  '</div>' +
                  '<div class="history-item-meta">' +
                    escapeHtml(String(doc.file_type || '').toUpperCase()) + ' · ' + sizeKb + ' KB' +
                    (doc.error_message ? ' · ' + escapeHtml(doc.error_message) : '') +
                  '</div>' +
                '</div>' +
              '</label>' +
              '<button type="button" class="history-delete-btn" data-action="delete-doc" data-doc-id="' + escapeHtml(doc.document_id) + '">Xóa</button>' +
            '</div>';
        }
        docsContent.innerHTML = html;
      }

      function renderComposerMeta() {
        const mode = state.analysisMode || 'AUTO';
        const selectedCount = Array.isArray(state.selectedDocumentIds) ? state.selectedDocumentIds.length : 0;
        const readyCount = Number(state.readyDocsCount || 0);
        modeSummaryBtn.classList.toggle('business', mode === 'BUSINESS_DOCS' || (mode === 'AUTO' && selectedCount > 0));
        if (mode === 'STANDARD') {
          modeSummaryBtn.textContent = 'Chế độ: Code thường';
        } else if (mode === 'BUSINESS_DOCS') {
          const count = selectedCount > 0 ? selectedCount : readyCount;
          modeSummaryBtn.textContent = 'Chế độ: Business Docs (' + count + ' tài liệu)';
        } else if (selectedCount > 0) {
          modeSummaryBtn.textContent = 'Chế độ: Tự động → Business Docs (' + selectedCount + ' đã chọn)';
        } else {
          modeSummaryBtn.textContent = 'Chế độ: Tự động' + (readyCount > 0 ? ' (' + readyCount + ' tài liệu sẵn sàng)' : '');
        }

        const cap = state.terminalCapture;
        if (!cap) {
          terminalCaptureBar.hidden = true;
          terminalCaptureBar.innerHTML = '';
          return;
        }
        terminalCaptureBar.hidden = false;
        const exitText = typeof cap.exitCode === 'number' ? 'exit ' + cap.exitCode : 'error';
        terminalCaptureBar.innerHTML =
          '<span class="terminal-capture-info" title="' + escapeHtml(cap.commandLine) + '">' +
            'Terminal lỗi (' + escapeHtml(exitText) + '): <strong>' + escapeHtml(cap.commandLine) + '</strong> (' + cap.lineCount + ' dòng)' +
          '</span>' +
          '<div class="terminal-capture-actions">' +
            '<button type="button" class="mini-toggle-btn' + (state.attachCapturedTerminal ? ' active' : '') + '" data-action="toggle-terminal-capture">' +
              (state.attachCapturedTerminal ? '✓ Đang đính kèm' : 'Đính kèm log') +
            '</button>' +
            '<button type="button" class="mini-toggle-btn" data-action="dismiss-terminal-capture" title="Bỏ qua log Terminal này">×</button>' +
          '</div>';
      }

      function renderHistory() {
        docsPanel.hidden = !docsOpen || modelOpen;
        historyPanel.hidden = modelOpen || docsOpen || !historyOpen;
        chatThread.hidden = modelOpen || docsOpen || historyOpen;
        docsBtn.classList.toggle('active-toggle', docsOpen);
        historyBtn.classList.toggle('active-toggle', !docsOpen && historyOpen);

        if (!historyOpen) {
          return;
        }

        if (historyState.loading) {
          historyContent.innerHTML =
            '<div class="loading-indicator"><div class="loading-left"><span class="spinner"></span><span>Đang tải danh sách phiên...</span></div></div>';
          return;
        }

        let html = '';
        if (historyState.error) {
          html +=
            '<div class="msg error"><div class="msg-body">' +
              escapeHtml(historyState.error) +
            '</div></div>';
        }

        const sessions = Array.isArray(historyState.sessions) ? historyState.sessions : [];
        if (sessions.length === 0) {
          html +=
            '<div class="empty-state">Chưa có phiên hội thoại nào được lưu.</div>';
          historyContent.innerHTML = html;
          return;
        }

        for (const s of sessions) {
          const isActive = state.sessionId && s.session_id === state.sessionId;
          const timeLabel = s.updated_at ? new Date(s.updated_at).toLocaleString() : '';
          const countLabel = typeof s.message_count === 'number' ? ' · ' + s.message_count + ' tin nhắn' : '';
          html +=
            '<div class="history-item' + (isActive ? ' active' : '') + '" data-session-id="' + escapeHtml(s.session_id) + '">' +
              '<div class="history-item-main">' +
                '<div class="history-item-title" title="' + escapeHtml(s.title) + '">' + escapeHtml(s.title) + '</div>' +
                '<div class="history-item-meta">' + escapeHtml(s.language || 'plaintext') + escapeHtml(countLabel) + (timeLabel ? ' · ' + escapeHtml(timeLabel) : '') + '</div>' +
              '</div>' +
              '<button type="button" class="history-delete-btn" data-action="delete-session" data-session-id="' + escapeHtml(s.session_id) + '">Xóa</button>' +
            '</div>';
        }

        historyContent.innerHTML = html;
      }

      function renderMessages() {
        if (!state.messages || state.messages.length === 0) {
          chatThread.innerHTML =
            '<div class="empty-state">' +
              '<h3>AI Coding Mentor</h3>' +
              '<div>Mở file mã nguồn (hoặc bôi đen đoạn code nghi ngờ lỗi), chọn cấp độ sư phạm bên dưới rồi đặt câu hỏi.</div>' +
              '<ul>' +
                '<li><strong>Level 1:</strong> Gợi ý câu hỏi tự kiểm tra</li>' +
                '<li><strong>Level 2:</strong> Giải thích nguyên nhân kỹ thuật</li>' +
                '<li><strong>Level 3:</strong> Đề xuất cách sửa &amp; Code Preview</li>' +
              '</ul>' +
            '</div>';
        } else {
          let html = '';
          for (let msgIdx = 0; msgIdx < state.messages.length; msgIdx++) {
            const msg = state.messages[msgIdx];
            const isLastMessage = msgIdx === state.messages.length - 1;
            if (msg.role === 'user') {
              const scope = msg.fileContext
                ? escapeHtml(msg.fileContext.relative_path) + ' · ' + escapeHtml(msg.fileContext.scope_mode) +
                  ' (' + msg.fileContext.start_line + '–' + msg.fileContext.end_line + ')'
                : '';
              html +=
                '<article class="msg user">' +
                  '<div class="msg-header">' +
                    '<span class="msg-role">Bạn</span>' +
                    '<span>' + escapeHtml(msg.timestamp) + '</span>' +
                  '</div>' +
                  '<div class="msg-body">' + renderTextBlock(msg.text) + '</div>' +
                  '<div class="msg-header">' +
                    '<span>' + scope + '</span>' +
                    '<span class="msg-level-tag">' + escapeHtml(LEVEL_LABELS[msg.level] || msg.level) + '</span>' +
                  '</div>' +
                '</article>';
            } else if (msg.role === 'error') {
              const actions = [];
              if (msg.openDocsAction) {
                actions.push('<button type="button" class="escalate-btn" data-action="open-docs-panel">Tải / Chọn tài liệu RAG</button>');
              }
              if (msg.retryable) {
                actions.push('<button type="button" class="retry-btn" data-action="retry-last">Thử lại</button>');
              }
              const retryHtml = actions.length > 0
                ? '<div class="msg-actions">' + actions.join('') + '</div>'
                : '';
              html +=
                '<article class="msg error">' +
                  '<div class="msg-header">' +
                    '<span class="msg-role">Lỗi</span>' +
                    '<span>' + escapeHtml(msg.timestamp) + '</span>' +
                  '</div>' +
                  '<div class="msg-body">' + escapeHtml(msg.text) + '</div>' +
                  retryHtml +
                '</article>';
            } else if (msg.role === 'info') {
              html +=
                '<article class="msg info">' +
                  '<div class="msg-header">' +
                    '<span class="msg-role">Thông báo</span>' +
                    '<span>' + escapeHtml(msg.timestamp) + '</span>' +
                  '</div>' +
                  '<div class="msg-body">' + escapeHtml(msg.text) + '</div>' +
                '</article>';
            } else {
              let specialBlocks = '';

              const fileFixes = Array.isArray(msg.suggestedFixes) ? msg.suggestedFixes : [];
              if (fileFixes.length > 0) {
                if (fileFixes.length > 1) {
                  specialBlocks +=
                    '<div class="msg-actions">' +
                      '<button type="button" class="apply-btn" data-action="apply-all-file-fixes" data-message-id="' + escapeHtml(msg.id) + '">Mở Diff tất cả (' + fileFixes.length + ' file)</button>' +
                    '</div>';
                }
                for (let fIdx = 0; fIdx < fileFixes.length; fIdx++) {
                  const fix = fileFixes[fIdx];
                  const label = escapeHtml(fix.relative_path) + ' (dòng ' + fix.start_line + '–' + fix.end_line + ')';
                  const summaryHtml = fix.summary
                    ? '<div class="fix-summary">' + escapeHtml(fix.summary) + '</div>'
                    : '';
                  specialBlocks +=
                    '<div class="suggested-fix">' +
                      '<div class="suggested-fix-header">' +
                        '<span>' + label + '</span>' +
                        '<div class="suggested-fix-actions">' +
                          '<button type="button" class="copy-btn" data-copy-target="suggested">Sao chép</button>' +
                          '<button type="button" class="apply-btn" data-action="apply-file-fix" data-message-id="' + escapeHtml(msg.id) + '" data-fix-index="' + fIdx + '">Xem Diff</button>' +
                          '<button type="button" class="accept-fix-btn" data-action="accept-file-fix" data-message-id="' + escapeHtml(msg.id) + '" data-fix-index="' + fIdx + '">Chấp nhận sửa</button>' +
                        '</div>' +
                      '</div>' +
                      summaryHtml +
                      '<pre><code>' + escapeHtml(fix.code) + '</code></pre>' +
                    '</div>';
                }
              } else if (msg.suggestedCode !== null && msg.suggestedCode !== undefined) {
                const targetLoc =
                  (msg.rootCauseAnalysis && (msg.rootCauseAnalysis.fix_location || msg.rootCauseAnalysis.root_cause)) || null;
                const previewTitle = targetLoc
                  ? escapeHtml(targetLoc.relative_path) + ' (dòng ' + targetLoc.start_line + '–' + targetLoc.end_line + ')'
                  : 'Code Preview';
                specialBlocks +=
                  '<div class="suggested-fix">' +
                    '<div class="suggested-fix-header">' +
                      '<span>' + previewTitle + '</span>' +
                      '<div class="suggested-fix-actions">' +
                        '<button type="button" class="copy-btn" data-copy-target="suggested">Sao chép</button>' +
                        '<button type="button" class="apply-btn" data-action="apply-fix" data-message-id="' + escapeHtml(msg.id) + '">Xem Diff</button>' +
                        '<button type="button" class="accept-fix-btn" data-action="accept-single-fix" data-message-id="' + escapeHtml(msg.id) + '">Áp dụng sửa</button>' +
                      '</div>' +
                    '</div>' +
                    '<pre><code>' + escapeHtml(msg.suggestedCode) + '</code></pre>' +
                  '</div>';
              }

              if (Array.isArray(msg.references) && msg.references.length > 0) {
                let refItemsHtml = '';
                for (const ref of msg.references) {
                  refItemsHtml +=
                    '<div class="ref-item">' +
                      '<div class="ref-title">' + escapeHtml(ref.title) + '</div>' +
                      '<div class="ref-meta">' +
                        '<span>' + escapeHtml(ref.source) + '</span>' +
                        '<span>· ' + escapeHtml(ref.programming_language) + '</span>' +
                      '</div>' +
                    '</div>';
                }
                specialBlocks +=
                  '<details class="references-box">' +
                    '<summary>Nguồn tham chiếu RAG (' + msg.references.length + ')</summary>' +
                    '<div class="ref-list">' + refItemsHtml + '</div>' +
                  '</details>';
              }

              if (msg.level === 'DETAILED_EXPLANATION' || msg.level === 'SOLUTION') {
                specialBlocks +=
                  '<div class="msg-actions">' +
                    '<button type="button" class="copy-btn" data-action="save-playbook" data-message-id="' + escapeHtml(msg.id) + '" title="Lưu tóm tắt lỗi & cách sửa này vào kho Tài liệu cá nhân">Lưu bài học vào RAG</button>' +
                  '</div>';
              }

              if (isLastMessage && !state.isLoading) {
                if (msg.level === 'BASIC_HINT') {
                  specialBlocks +=
                    '<div class="msg-actions">' +
                      '<button type="button" class="escalate-btn" data-action="escalate-level" data-target-level="DETAILED_EXPLANATION">Giải thích sâu hơn (Level 2) →</button>' +
                    '</div>';
                } else if (msg.level === 'DETAILED_EXPLANATION') {
                  specialBlocks +=
                    '<div class="msg-actions">' +
                      '<button type="button" class="escalate-btn" data-action="escalate-level" data-target-level="SOLUTION">Xem giải pháp (Level 3) →</button>' +
                    '</div>';
                }
              }

              const usedDocs = Array.isArray(msg.usedUserDocs) ? msg.usedUserDocs : [];
              const modeTag = msg.analysisMode === 'BUSINESS_DOCS'
                ? '<span class="msg-level-tag">Business Docs</span>'
                : '';
              const docsBanner = usedDocs.length > 0
                ? '<div class="used-docs-banner">Đã đối chiếu tài liệu cá nhân: ' + escapeHtml(usedDocs.join(', ')) + '</div>'
                : '';

              let rcaBanner = '';
              const rca = msg.rootCauseAnalysis;
              if (rca && (rca.crash_site || rca.root_cause)) {
                let pills = '';
                if (rca.crash_site) {
                  const cs = rca.crash_site;
                  pills +=
                    '<button type="button" class="rca-pill rca-pill-crash" data-action="jump-location" data-loc="' +
                    escapeHtml(JSON.stringify(cs)) +
                    '" title="Nhảy tới dòng phát sinh lỗi (Crash Site)">' +
                    '<span class="rca-dot rca-dot-crash"></span>' +
                    '<span>Crash · ' + escapeHtml(cs.relative_path) + ':' + cs.start_line + '</span>' +
                    '</button>';
                }
                if (rca.root_cause) {
                  const rc = rca.root_cause;
                  pills +=
                    '<button type="button" class="rca-pill rca-pill-root" data-action="jump-location" data-loc="' +
                    escapeHtml(JSON.stringify(rc)) +
                    '" title="Nhảy tới dòng nguyên nhân gốc (Root Cause)">' +
                    '<span class="rca-dot rca-dot-root"></span>' +
                    '<span>Root Cause · ' + escapeHtml(rc.relative_path) + ':' + rc.start_line + '</span>' +
                    '</button>';
                }
                let traceHtml = '';
                if (Array.isArray(rca.data_flow_trace) && rca.data_flow_trace.length > 0) {
                  traceHtml = '<ul class="rca-trace">' +
                    rca.data_flow_trace.map(function (t) { return '<li>' + escapeHtml(t) + '</li>'; }).join('') +
                    '</ul>';
                }
                rcaBanner =
                  '<div class="rca-card">' +
                    '<div class="rca-pills">' + pills + '</div>' +
                    traceHtml +
                  '</div>';
              }

              html +=
                '<article class="msg assistant">' +
                  '<div class="msg-header">' +
                    '<span class="msg-role">Mentor ' + modeTag + '</span>' +
                    '<span class="msg-level-tag">' + escapeHtml(LEVEL_LABELS[msg.level] || msg.level) + '</span>' +
                  '</div>' +
                  docsBanner +
                  rcaBanner +
                  '<div class="msg-body">' + renderMarkdown(msg.answer) + '</div>' +
                  specialBlocks +
                '</article>';
            }
          }

          if (state.isLoading) {
            const phaseText = state.loadingPhase || 'AI Mentor đang phân tích lỗi...';
            html +=
              '<div class="loading-indicator">' +
                '<div class="loading-left">' +
                  '<span class="spinner"></span>' +
                  '<span>' + escapeHtml(phaseText) + '</span>' +
                '</div>' +
                '<button type="button" class="cancel-btn" data-action="cancel-request">Dừng</button>' +
              '</div>';
          }

          chatThread.innerHTML = html;
        }

        chatThread.scrollTop = chatThread.scrollHeight;
      }

      function renderControls() {
        for (const btn of levelButtons) {
          const isSelected = btn.getAttribute('data-level') === state.selectedLevel;
          btn.classList.toggle('active', isSelected);
          btn.disabled = state.isLoading;
        }
        levelCaption.textContent = LEVEL_DESCRIPTIONS[state.selectedLevel] || '';
        sendBtn.disabled = state.isLoading;
        sendBtn.textContent = state.isLoading ? 'Đang gửi...' : 'Send';
        newSessionBtn.disabled = state.isLoading;
        renderComposerMeta();
      }

      function renderAll() {
        renderHealth();
        renderContext();
        renderDocsPanel();
        renderHistory();
        renderMessages();
        renderControls();
      }

      function showWebviewError(errText) {
        state.isLoading = false;
        state.loadingPhase = '';
        state.messages = Array.isArray(state.messages) ? state.messages : [];
        state.messages.push({
          id: 'client-err-' + Date.now(),
          role: 'error',
          text: String(errText || 'Đã xảy ra lỗi giao diện Webview.'),
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        });
        renderMessages();
        renderControls();
      }

      function submitQuestion(e) {
        if (e && typeof e.preventDefault === 'function') {
          e.preventDefault();
        }
        try {
          if (state.isLoading) {
            return;
          }
          const text = messageInput.value.trim();
          if (!text) {
            return;
          }
          if (historyOpen || docsOpen) {
            historyOpen = false;
            docsOpen = false;
            renderHistory();
            renderDocsPanel();
          }

          const previewCtx = state.context
            ? {
                relative_path: state.context.relative_path,
                scope_mode: state.context.scope_mode,
                start_line: state.context.start_line,
                end_line: state.context.end_line,
                document_version: state.context.document_version ?? 1
              }
            : {
                relative_path: '(chưa mở file)',
                scope_mode: 'ACTIVE_FILE',
                start_line: 1,
                end_line: 1,
                document_version: 1
              };

          messageInput.value = '';
          state.messages = Array.isArray(state.messages) ? state.messages : [];
          state.messages.push({
            id: 'pending-' + Date.now(),
            role: 'user',
            text: text,
            level: state.selectedLevel,
            fileContext: previewCtx,
            errorCount: state.context ? state.context.error_count : 0,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
          });
          state.isLoading = true;
          state.loadingPhase = 'Đang thu thập ngữ cảnh...';
          renderMessages();
          renderControls();

          vscode.postMessage({
            command: 'sendMessage',
            message: text,
            selectedLevel: state.selectedLevel
          });
        } catch (err) {
          showWebviewError(err && err.message ? err.message : String(err));
        }
      }

      statusBadge.addEventListener('click', function () {
        if (!state.health || state.health.mode !== 'mock') {
          statusText.textContent = 'Đang kiểm tra...';
        }
        vscode.postMessage({ command: 'checkHealth' });
      });

      if (switchBackendBtn) {
        switchBackendBtn.addEventListener('click', function () {
          statusText.textContent = 'Đang kết nối...';
          vscode.postMessage({ command: 'switchToBackend' });
        });
      }

      function toggleModelPicker() {
        modelOpen = !modelOpen;
        if (modelOpen) {
          modelSubView = 'picker';
          modelState.error = null;
          modelState.notice = null;
          docsOpen = false;
          historyOpen = false;
          vscode.postMessage({ command: 'getLlmConfig' });
        }
        renderModelPanel();
      }

      if (modelBtn) {
        modelBtn.addEventListener('click', toggleModelPicker);
      }

      if (modelQuickBtn) {
        modelQuickBtn.addEventListener('click', toggleModelPicker);
      }

      if (modelRefreshBtn) {
        modelRefreshBtn.addEventListener('click', function () {
          vscode.postMessage({ command: 'getLlmConfig' });
        });
      }

      if (modelCloseBtn) {
        modelCloseBtn.addEventListener('click', function () {
          modelOpen = false;
          renderModelPanel();
        });
      }

      if (modelVaultCloseBtn) {
        modelVaultCloseBtn.addEventListener('click', function () {
          modelOpen = false;
          renderModelPanel();
        });
      }

      if (openKeyVaultBtn) {
        openKeyVaultBtn.addEventListener('click', function () {
          modelSubView = 'vault';
          modelState.needApiKeyFor = null;
          modelState.pendingModel = null;
          renderModelPanel();
        });
      }

      if (vaultBackBtn) {
        vaultBackBtn.addEventListener('click', function () {
          modelSubView = 'picker';
          modelState.needApiKeyFor = null;
          modelState.pendingModel = null;
          renderModelPanel();
        });
      }

      if (modelPickerList) {
        modelPickerList.addEventListener('click', function (e) {
          const t = e.target;
          if (!(t instanceof HTMLElement)) { return; }
          const row = t.closest('[data-model-index]');
          if (!row) { return; }
          const idx = Number(row.getAttribute('data-model-index'));
          const item = MODEL_CATALOG[idx];
          if (!item || modelState.saving) { return; }
          modelState.error = null;
          modelState.notice = null;
          modelState.saving = true;
          renderModelPanel();
          vscode.postMessage({
            command: 'selectModel',
            provider: item.provider,
            base_url: item.baseUrl,
            model: item.model,
            providerVaultId: item.vaultId
          });
        });
      }

      if (modelVaultList) {
        modelVaultList.addEventListener('click', function (e) {
          const t = e.target;
          if (!(t instanceof HTMLElement)) { return; }

          const guideBtn = t.closest('[data-guide-url]');
          if (guideBtn) {
            const url = guideBtn.getAttribute('data-guide-url') || '';
            if (url) {
              vscode.postMessage({ command: 'openProviderGuideUrl', url: url });
            }
            return;
          }

          const saveBtn = t.closest('[data-vault-save]');
          if (saveBtn) {
            const vaultId = saveBtn.getAttribute('data-vault-save');
            const input = vaultId ? modelVaultList.querySelector('[data-vault-input="' + vaultId + '"]') : null;
            const rawKey = input && input instanceof HTMLInputElement ? input.value.trim() : '';
            if (!vaultId || !rawKey) {
              modelState.error = 'Vui lòng dán API Key trước khi bấm Lưu.';
              renderModelPanel();
              return;
            }
            const activateModel =
              modelState.needApiKeyFor === vaultId && modelState.pendingModel
                ? modelState.pendingModel
                : null;
            modelState.error = null;
            modelState.notice = null;
            modelState.saving = true;
            renderModelPanel();
            vscode.postMessage({
              command: 'saveProviderKey',
              providerVaultId: vaultId,
              apiKey: rawKey,
              activateModel: activateModel
            });
            return;
          }

          const delBtn = t.closest('[data-vault-delete]');
          if (delBtn) {
            const vaultId = delBtn.getAttribute('data-vault-delete');
            if (vaultId) {
              vscode.postMessage({ command: 'deleteProviderKey', providerVaultId: vaultId });
            }
            return;
          }

          const customSaveBtn = t.closest('#customModelSaveBtn');
          if (customSaveBtn) {
            const pEl = document.getElementById('customProviderSelect');
            const urlEl = document.getElementById('customBaseUrlInput');
            const mEl = document.getElementById('customModelNameInput');
            const kEl = document.getElementById('customApiKeyInput');
            const provider = pEl && pEl instanceof HTMLSelectElement ? pEl.value : 'openai_compatible';
            const baseUrl = urlEl && urlEl instanceof HTMLInputElement ? urlEl.value.trim() : '';
            const modelName = mEl && mEl instanceof HTMLInputElement ? mEl.value.trim() : '';
            const rawKey = kEl && kEl instanceof HTMLInputElement ? kEl.value.trim() : '';
            if (!baseUrl || !modelName) {
              modelState.error = 'Vui lòng nhập đầy đủ Base URL và Tên model.';
              renderModelPanel();
              return;
            }
            modelState.error = null;
            modelState.notice = null;
            modelState.saving = true;
            renderModelPanel();
            vscode.postMessage({
              command: 'saveLlmConfig',
              config: {
                provider: provider,
                base_url: baseUrl,
                model: modelName,
                api_key: rawKey.length > 0 ? rawKey : null,
                allow_remote: false
              }
            });
          }
        });
      }

      docsBtn.addEventListener('click', function () {
        modelOpen = false;
        docsOpen = !docsOpen;
        if (docsOpen) {
          historyOpen = false;
          vscode.postMessage({ command: 'listDocuments' });
        }
        renderDocsPanel();
      });

      docsUploadBtn.addEventListener('click', function () {
        vscode.postMessage({ command: 'uploadDocument' });
      });

      if (docsSyncBtn) {
        docsSyncBtn.addEventListener('click', function () {
          vscode.postMessage({ command: 'syncWorkspaceDocs' });
        });
      }

      if (docsAuditBtn) {
        docsAuditBtn.addEventListener('click', function () {
          docsOpen = false;
          renderDocsPanel();
          vscode.postMessage({ command: 'runSpecComplianceAudit' });
        });
      }

      if (docsFilterAllBtn) {
        docsFilterAllBtn.addEventListener('click', function () {
          docsState.projectOnly = false;
          renderDocsPanel();
          vscode.postMessage({ command: 'setDocsProjectFilter', projectOnly: false });
        });
      }

      if (docsFilterProjectBtn) {
        docsFilterProjectBtn.addEventListener('click', function () {
          docsState.projectOnly = true;
          renderDocsPanel();
          vscode.postMessage({ command: 'setDocsProjectFilter', projectOnly: true });
        });
      }

      docsRefreshBtn.addEventListener('click', function () {
        vscode.postMessage({ command: 'listDocuments' });
      });

      docsCloseBtn.addEventListener('click', function () {
        docsOpen = false;
        renderDocsPanel();
      });

      for (const mBtn of docsModeButtons) {
        mBtn.addEventListener('click', function () {
          const mode = mBtn.getAttribute('data-mode');
          if (mode) {
            state.analysisMode = mode;
            renderDocsPanel();
            renderControls();
            vscode.postMessage({ command: 'setAnalysisMode', analysisMode: mode });
          }
        });
      }

      docsContent.addEventListener('change', function (e) {
        const target = e.target;
        if (!(target instanceof HTMLInputElement)) {
          return;
        }
        if (target.getAttribute('data-action') === 'toggle-doc') {
          const docId = target.getAttribute('data-doc-id');
          if (docId) {
            vscode.postMessage({ command: 'toggleDocumentSelection', documentId: docId });
          }
        }
      });

      docsContent.addEventListener('click', function (e) {
        const target = e.target;
        if (!(target instanceof HTMLElement)) {
          return;
        }
        const delBtn = target.closest('[data-action="delete-doc"]');
        if (delBtn) {
          const docId = delBtn.getAttribute('data-doc-id');
          if (docId) {
            vscode.postMessage({ command: 'deleteDocument', documentId: docId });
          }
        }
      });

      modeSummaryBtn.addEventListener('click', function () {
        docsOpen = true;
        historyOpen = false;
        renderDocsPanel();
        vscode.postMessage({ command: 'listDocuments' });
      });

      terminalCaptureBar.addEventListener('click', function (e) {
        const target = e.target;
        if (!(target instanceof HTMLElement)) {
          return;
        }
        if (target.closest('[data-action="toggle-terminal-capture"]')) {
          vscode.postMessage({ command: 'toggleAttachCapturedTerminal' });
          return;
        }
        if (target.closest('[data-action="dismiss-terminal-capture"]')) {
          vscode.postMessage({ command: 'dismissCapturedTerminal' });
        }
      });

      historyBtn.addEventListener('click', function () {
        historyOpen = !historyOpen;
        if (historyOpen) {
          docsOpen = false;
          vscode.postMessage({ command: 'listSessions', limit: 20, offset: 0 });
        }
        renderHistory();
      });

      historyRefreshBtn.addEventListener('click', function () {
        vscode.postMessage({ command: 'listSessions', limit: 20, offset: 0 });
      });

      historyCloseBtn.addEventListener('click', function () {
        historyOpen = false;
        renderHistory();
      });

      historyContent.addEventListener('click', function (e) {
        const target = e.target;
        if (!(target instanceof HTMLElement)) {
          return;
        }
        const delBtn = target.closest('[data-action="delete-session"]');
        if (delBtn) {
          e.stopPropagation();
          const delId = delBtn.getAttribute('data-session-id');
          if (delId) {
            vscode.postMessage({ command: 'deleteSession', sessionId: delId });
          }
          return;
        }
        const item = target.closest('.history-item');
        if (item) {
          const sid = item.getAttribute('data-session-id');
          if (sid) {
            vscode.postMessage({ command: 'loadSession', sessionId: sid });
          }
        }
      });

      newSessionBtn.addEventListener('click', function () {
        historyOpen = false;
        docsOpen = false;
        vscode.postMessage({ command: 'newSession' });
      });

      for (const btn of levelButtons) {
        btn.addEventListener('click', function () {
          const level = btn.getAttribute('data-level');
          if (level) {
            state.selectedLevel = level;
            renderControls();
            vscode.postMessage({ command: 'selectLevel', selectedLevel: level });
          }
        });
      }

      sendBtn.addEventListener('click', submitQuestion);

      messageInput.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          submitQuestion(e);
        }
      });

      chatThread.addEventListener('click', function (e) {
        const target = e.target;
        if (!(target instanceof HTMLElement)) {
          return;
        }

        const cancelBtn = target.closest('[data-action="cancel-request"]');
        if (cancelBtn) {
          vscode.postMessage({ command: 'cancelRequest' });
          return;
        }

        const openDocsBtn = target.closest('[data-action="open-docs-panel"]');
        if (openDocsBtn) {
          docsOpen = true;
          historyOpen = false;
          renderDocsPanel();
          vscode.postMessage({ command: 'listDocuments' });
          return;
        }

        const retryBtn = target.closest('[data-action="retry-last"]');
        if (retryBtn) {
          vscode.postMessage({ command: 'retryLast' });
          return;
        }

        const escalateBtn = target.closest('[data-action="escalate-level"]');
        if (escalateBtn) {
          if (state.isLoading) {
            return;
          }
          const targetLevel = escalateBtn.getAttribute('data-target-level');
          if (!targetLevel) {
            return;
          }
          const previewCtx = state.context
            ? {
                relative_path: state.context.relative_path,
                scope_mode: state.context.scope_mode,
                start_line: state.context.start_line,
                end_line: state.context.end_line,
                document_version: state.context.document_version ?? 1
              }
            : {
                relative_path: '(chưa mở file)',
                scope_mode: 'ACTIVE_FILE',
                start_line: 1,
                end_line: 1,
                document_version: 1
              };
          state.selectedLevel = targetLevel;
          state.messages = Array.isArray(state.messages) ? state.messages : [];
          state.messages.push({
            id: 'pending-escalate-' + Date.now(),
            role: 'user',
            text: targetLevel === 'SOLUTION' ? 'Xem giải pháp (Level 3)' : 'Giải thích sâu hơn (Level 2)',
            level: targetLevel,
            fileContext: previewCtx,
            errorCount: state.context ? state.context.error_count : 0,
            timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
          });
          state.isLoading = true;
          state.loadingPhase = 'Đang nâng cấp cấp độ hướng dẫn...';
          renderMessages();
          renderControls();
          vscode.postMessage({
            command: 'escalateLevel',
            targetLevel: targetLevel
          });
          return;
        }

        const acceptSingleBtn = target.closest('[data-action="accept-single-fix"]');
        if (acceptSingleBtn) {
          const messageId = acceptSingleBtn.getAttribute('data-message-id') || '';
          const matched = (state.messages || []).find(function (m) {
            return m && m.id === messageId;
          });
          const container = acceptSingleBtn.closest('.suggested-fix');
          const codeEl = container ? container.querySelector('pre code') : null;
          const suggestedCode = matched && typeof matched.suggestedCode === 'string'
            ? matched.suggestedCode
            : (codeEl ? codeEl.textContent || '' : '');
          const rcaLoc = matched && matched.rootCauseAnalysis
            ? (matched.rootCauseAnalysis.fix_location || matched.rootCauseAnalysis.root_cause)
            : null;
          const fc = matched ? matched.fileContext : null;
          const fixPayload = rcaLoc
            ? {
                relative_path: rcaLoc.relative_path,
                start_line: rcaLoc.start_line,
                end_line: rcaLoc.end_line,
                code: suggestedCode
              }
            : (fc
                ? {
                    relative_path: fc.relative_path,
                    start_line: fc.start_line,
                    end_line: fc.end_line,
                    code: suggestedCode
                  }
                : null);
          if (fixPayload) {
            vscode.postMessage({ command: 'applyFileFix', fix: fixPayload, directAccept: true });
          }
          return;
        }

        const applyBtn = target.closest('[data-action="apply-fix"]');
        if (applyBtn) {
          const messageId = applyBtn.getAttribute('data-message-id') || '';
          const matched = (state.messages || []).find(function (m) {
            return m && m.id === messageId;
          });
          const container = applyBtn.closest('.suggested-fix');
          const codeEl = container ? container.querySelector('pre code') : null;
          const suggestedCode = matched && typeof matched.suggestedCode === 'string'
            ? matched.suggestedCode
            : (codeEl ? codeEl.textContent || '' : '');
          vscode.postMessage({
            command: 'applySuggestedCode',
            messageId: messageId,
            suggestedCode: suggestedCode,
            fileContext: matched ? matched.fileContext || null : null
          });
          return;
        }

        const jumpBtn = target.closest('[data-action="jump-location"]');
        if (jumpBtn) {
          const rawLoc = jumpBtn.getAttribute('data-loc') || '';
          try {
            const parsedLoc = JSON.parse(rawLoc);
            vscode.postMessage({ command: 'jumpToLocation', location: parsedLoc });
          } catch (_err) {
            // ignore malformed location
          }
          return;
        }

        const applyFileFixBtn = target.closest('[data-action="apply-file-fix"], [data-action="accept-file-fix"]');
        if (applyFileFixBtn) {
          const messageId = applyFileFixBtn.getAttribute('data-message-id') || '';
          const fixIdx = Number(applyFileFixBtn.getAttribute('data-fix-index') || '-1');
          const directAccept = applyFileFixBtn.getAttribute('data-action') === 'accept-file-fix';
          const matched = (state.messages || []).find(function (m) {
            return m && m.id === messageId;
          });
          const fix = matched && Array.isArray(matched.suggestedFixes) ? matched.suggestedFixes[fixIdx] : null;
          if (fix) {
            vscode.postMessage({ command: 'applyFileFix', fix: fix, directAccept: directAccept });
          }
          return;
        }

        const applyAllBtn = target.closest('[data-action="apply-all-file-fixes"]');
        if (applyAllBtn) {
          const messageId = applyAllBtn.getAttribute('data-message-id') || '';
          const matched = (state.messages || []).find(function (m) {
            return m && m.id === messageId;
          });
          if (matched && Array.isArray(matched.suggestedFixes) && matched.suggestedFixes.length > 0) {
            vscode.postMessage({ command: 'applyAllFileFixes', fixes: matched.suggestedFixes });
          }
          return;
        }

        const savePlaybookBtn = target.closest('[data-action="save-playbook"]');
        if (savePlaybookBtn) {
          const messageId = savePlaybookBtn.getAttribute('data-message-id') || '';
          if (messageId) {
            savePlaybookBtn.textContent = 'Đang lưu...';
            vscode.postMessage({ command: 'savePlaybook', messageId: messageId });
            setTimeout(function () {
              savePlaybookBtn.textContent = 'Đã lưu bài học';
            }, 900);
          }
          return;
        }

        const btn = target.closest('.copy-btn');
        if (!btn) {
          return;
        }
        const container = btn.closest('.code-card, .suggested-fix');
        const codeEl = container ? container.querySelector('pre code') : null;
        if (!codeEl) {
          return;
        }
        const textToCopy = codeEl.textContent || '';
        vscode.postMessage({ command: 'copyText', text: textToCopy });

        const originalLabel = btn.textContent;
        btn.textContent = 'Đã chép!';
        setTimeout(function () {
          btn.textContent = originalLabel;
        }, 1400);
      });

      window.addEventListener('message', function (event) {
        try {
          const msg = event.data;
          if (!msg || typeof msg !== 'object') {
            return;
          }
          if (msg.type === 'stateSync') {
            state = msg.state;
            renderAll();
          } else if (msg.type === 'contextUpdate') {
            state.context = msg.context;
            renderContext();
          } else if (msg.type === 'healthUpdate') {
            state.health = msg.health;
            renderHealth();
          } else if (msg.type === 'historyUpdate') {
            historyState = msg.history || { sessions: [], loading: false, error: null };
            renderHistory();
          } else if (msg.type === 'docsUpdate') {
            docsState = msg.docs || { documents: [], selectedIds: [], analysisMode: state.analysisMode, loading: false, error: null };
            if (Array.isArray(docsState.selectedIds)) {
              state.selectedDocumentIds = docsState.selectedIds;
            }
            if (docsState.analysisMode) {
              state.analysisMode = docsState.analysisMode;
            }
            if (Array.isArray(docsState.documents)) {
              state.readyDocsCount = docsState.documents.filter(function (d) { return d && d.status === 'SUCCESS'; }).length;
            }
            renderDocsPanel();
            renderControls();
          } else if (msg.type === 'llmConfigUpdate') {
            if (msg.config) {
              modelState.config = msg.config;
            }
            if (msg.keyVault) {
              modelState.keyVault = msg.keyVault;
            }
            if (Object.prototype.hasOwnProperty.call(msg, 'needApiKeyFor')) {
              modelState.needApiKeyFor = msg.needApiKeyFor || null;
              if (modelState.needApiKeyFor) {
                modelSubView = 'vault';
              }
            }
            if (Object.prototype.hasOwnProperty.call(msg, 'pendingModel')) {
              modelState.pendingModel = msg.pendingModel || null;
            }
            if (msg.config && !modelState.needApiKeyFor && !msg.error && modelSubView === 'vault' && msg.notice && msg.notice.indexOf('Đã chuyển') === 0) {
              modelSubView = 'picker';
            }
            modelState.saving = Boolean(msg.saving);
            modelState.error = msg.error || null;
            modelState.notice = msg.notice || null;
            renderModelPanel();
          } else if (msg.type === 'terminalCaptureUpdate') {
            state.terminalCapture = msg.terminalCapture || null;
            state.attachCapturedTerminal = Boolean(msg.attachCapturedTerminal);
            renderControls();
          } else if (msg.type === 'closeHistory') {
            historyOpen = false;
            renderHistory();
          } else if (msg.type === 'focusInput') {
            messageInput.focus();
          } else if (msg.type === 'restoreInput') {
            if (!messageInput.value) {
              messageInput.value = msg.text || '';
            }
            messageInput.focus();
          } else if (msg.type === 'prefillInput') {
            messageInput.value = msg.text || '';
            messageInput.focus();
          }
        } catch (err) {
          showWebviewError(err && err.message ? err.message : String(err));
        }
      });

      vscode.postMessage({ command: 'ready' });
    })();
  </script>
</body>
</html>`;
  }
}
