import * as path from 'path';
import * as vscode from 'vscode';
import {
  ContextPreview,
  DiagnosticItem,
  DiagnosticSeverityLabel,
  FileContext,
  RelatedCodeContext,
  ScopeMode,
} from '../types/contract';
import { redactSecrets } from './sanitizer';

export interface CollectedCodeContext {
  code: string;
  language: string;
  diagnostics: DiagnosticItem[];
  file_context: FileContext;
  selectionRange: vscode.Range | null;
  related_contexts?: RelatedCodeContext[];
}

export type CollectContextResult =
  | { ok: true; data: CollectedCodeContext }
  | { ok: false; reason: 'NO_ACTIVE_EDITOR'; message: string };

export interface CollectOptions {
  autoCollectDiagnostics?: boolean;
}

export interface SmartCollectOptions extends CollectOptions {
  terminalLog?: string | null;
  maxCodeLines?: number;
  enableRelatedContexts?: boolean;
}

export interface StackTraceLocation {
  filePath: string;
  line: number;
}

export interface CandidateIdentifier {
  name: string;
  relLine: number;
  character: number;
}

const MAX_RELATED_CONTEXTS = 7;
const MAX_TOTAL_RELATED_LINES = 240;
const MAX_SINGLE_RELATED_LINES = 40;
const MAX_HEADER_LINES = 20;
const MAX_HOP2_SOURCES = 3;
const DEFAULT_MAX_CODE_LINES = 300;
const IGNORED_PATH_SEGMENTS = new Set([
  'node_modules',
  '.venv',
  'venv',
  'site-packages',
  'dist-packages',
  '__pycache__',
  '.git',
]);
const IGNORED_IDENTIFIERS = new Set([
  'if', 'else', 'elif', 'for', 'while', 'do', 'switch', 'case', 'break', 'continue',
  'return', 'yield', 'pass', 'raise', 'throw', 'try', 'catch', 'except', 'finally',
  'def', 'class', 'function', 'async', 'await', 'lambda', 'import', 'from', 'as',
  'export', 'default', 'const', 'let', 'var', 'new', 'delete', 'typeof', 'instanceof',
  'public', 'private', 'protected', 'static', 'final', 'void', 'int', 'float', 'double',
  'bool', 'boolean', 'str', 'string', 'char', 'long', 'short', 'byte', 'auto', 'struct',
  'enum', 'interface', 'type', 'extends', 'implements', 'package', 'namespace', 'using',
  'true', 'false', 'True', 'False', 'null', 'None', 'undefined', 'nil', 'this', 'self',
  'super', 'and', 'or', 'not', 'in', 'is', 'with', 'print', 'len', 'range', 'list',
  'dict', 'set', 'tuple', 'str', 'int', 'float', 'console', 'log', 'Math', 'Object',
  'Array', 'String', 'Number', 'Boolean', 'Promise', 'Error', 'System', 'out', 'println',
  'std', 'cout', 'cin', 'endl', 'vector', 'map', 'size', 'push_back',
]);

/**
 * Parses file path and 1-based line number frames from Python, JS/TS, Java, and C++ stack traces.
 */
export function parseStackTraceLocations(
  terminalLog: string | null | undefined
): StackTraceLocation[] {
  if (!terminalLog || !terminalLog.trim()) {
    return [];
  }
  const results: StackTraceLocation[] = [];
  const seen = new Set<string>();
  const add = (filePath: string, lineRaw: string) => {
    const cleaned = filePath.trim().replace(/^["']|["']$/g, '');
    const line = Number.parseInt(lineRaw, 10);
    if (!cleaned || !Number.isFinite(line) || line < 1) {
      return;
    }
    const key = `${cleaned.toLowerCase()}:${line}`;
    if (!seen.has(key)) {
      seen.add(key);
      results.push({ filePath: cleaned, line });
    }
  };

  const lines = terminalLog.split(/\r?\n/);
  for (const line of lines) {
    // Python: File "path/to/file.py", line 900, in func
    const pyMatch = line.match(/File\s+"([^"]+)",\s+line\s+(\d+)/);
    if (pyMatch) {
      add(pyMatch[1], pyMatch[2]);
      continue;
    }
    // JS/TS: at fn (path/to/file.ts:900:12) or at path/to/file.js:900:12
    const jsMatch = line.match(/(?:\(|at\s+)([^\s()]+?\.(?:[cm]?[jt]sx?)):(\d+):\d+\)?/);
    if (jsMatch) {
      add(jsMatch[1], jsMatch[2]);
      continue;
    }
    // Java: at pkg.Class.method(OrderService.java:900)
    const javaMatch = line.match(/\(([A-Za-z0-9_.-]+\.java):(\d+)\)/);
    if (javaMatch) {
      add(javaMatch[1], javaMatch[2]);
      continue;
    }
    // C/C++: path/file.cpp:900:15: error: ...
    const cppMatch = line.match(/([^\s:]+?\.(?:cpp|cc|cxx|c|hpp|h)):(\d+):\d+:/);
    if (cppMatch) {
      add(cppMatch[1], cppMatch[2]);
    }
  }
  return results;
}

/**
 * Computes a bounded 1-based line window around an error anchor line for large files.
 */
export function computeFocusedWindow(
  totalLines: number,
  anchorLine: number,
  maxLines: number,
  enclosingStart?: number,
  enclosingEnd?: number
): { startLine: number; endLine: number } {
  const safeTotal = Math.max(1, totalLines);
  const safeMax = Math.max(1, maxLines);
  const safeAnchor = Math.min(safeTotal, Math.max(1, anchorLine));

  if (
    enclosingStart !== undefined &&
    enclosingEnd !== undefined &&
    enclosingStart >= 1 &&
    enclosingEnd >= enclosingStart &&
    enclosingEnd - enclosingStart + 1 <= safeMax
  ) {
    const pad = Math.min(3, Math.floor((safeMax - (enclosingEnd - enclosingStart + 1)) / 2));
    return {
      startLine: Math.max(1, enclosingStart - pad),
      endLine: Math.min(safeTotal, enclosingEnd + pad),
    };
  }

  const radius = Math.min(40, Math.floor((safeMax - 1) / 2));
  let startLine = Math.max(1, safeAnchor - radius);
  let endLine = Math.min(safeTotal, safeAnchor + radius);
  if (endLine - startLine + 1 > safeMax) {
    endLine = startLine + safeMax - 1;
  }
  return { startLine, endLine };
}

/**
 * Extracts unique non-keyword identifier occurrences from a code snippet,
 * prioritizing function/method calls and member accesses over declaration headers,
 * ordered by proximity to the anchor line index (0-based within codeLines).
 */
export function extractCandidateIdentifiers(
  codeLines: string[],
  anchorRelIdx: number,
  maxCount: number = 12
): CandidateIdentifier[] {
  if (codeLines.length === 0) {
    return [];
  }
  const safeAnchor = Math.min(codeLines.length - 1, Math.max(0, anchorRelIdx));
  const orderedIndices = codeLines
    .map((_, idx) => idx)
    .sort((a, b) => Math.abs(a - safeAnchor) - Math.abs(b - safeAnchor));

  const seen = new Set<string>();
  const highPriority: CandidateIdentifier[] = [];
  const normalPriority: CandidateIdentifier[] = [];
  const identRegex = /\b([A-Za-z_][A-Za-z0-9_]{2,})\b/g;

  for (const relLine of orderedIndices) {
    const lineText = codeLines[relLine];
    const trimmed = lineText.trim();
    if (!trimmed || trimmed.startsWith('#') || trimmed.startsWith('//')) {
      continue;
    }
    const isDeclHeader = /^(?:async\s+)?(?:def|class|function)\s+/.test(trimmed);
    identRegex.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = identRegex.exec(lineText)) !== null) {
      const name = match[1];
      if (IGNORED_IDENTIFIERS.has(name) || seen.has(name)) {
        continue;
      }
      if (isDeclHeader && relLine === 0) {
        continue;
      }
      seen.add(name);
      const afterChar = lineText.slice(match.index + name.length).trimStart()[0];
      const beforeChar = match.index > 0 ? lineText[match.index - 1] : '';
      const isCallOrMember = afterChar === '(' || beforeChar === '.';
      const entry = { name, relLine, character: match.index };
      if (isCallOrMember) {
        highPriority.push(entry);
      } else {
        normalPriority.push(entry);
      }
    }
  }
  return [...highPriority, ...normalPriority].slice(0, maxCount);
}

/**
 * Extracts local module names from Python and JS/TS import statements as a fallback
 * when LSP definition provider only jumps to an import line or is unavailable.
 */
export function parseLocalImportModules(sourceText: string): string[] {
  const modules: string[] = [];
  const seen = new Set<string>();
  const add = (raw: string) => {
    const cleaned = raw.trim().replace(/^['"]|['"]$/g, '');
    if (!cleaned || seen.has(cleaned)) {
      return;
    }
    seen.add(cleaned);
    modules.push(cleaned);
  };

  for (const line of sourceText.split(/\r?\n/)) {
    // Python: from pkg.file_c import fn  |  import file_c
    const pyFrom = line.match(/^\s*from\s+(\.?[A-Za-z0-9_.]+)\s+import\s+/);
    if (pyFrom) {
      add(pyFrom[1]);
      continue;
    }
    const pyImp = line.match(/^\s*import\s+([A-Za-z0-9_.]+)/);
    if (pyImp) {
      add(pyImp[1]);
      continue;
    }
    // JS/TS: import ... from './fileC'  |  require('./fileC')
    const jsFrom = line.match(/(?:from\s+|require\s*\(\s*)(['"])(\.[^'"]+)\1/);
    if (jsFrom) {
      add(jsFrom[2]);
    }
  }
  return modules;
}

/**
 * Collects active editor code (SELECTION or ACTIVE_FILE), document version,
 * 1-indexed IDE diagnostics, and optional Smart Context (focused window for large files,
 * LSP definitions across lines/files, and workspace stack-trace frames).
 */
export class ContextCollector {
  public collect(options: CollectOptions = {}): CollectContextResult {
    const editor = vscode.window.activeTextEditor;
    if (!editor) {
      return {
        ok: false,
        reason: 'NO_ACTIVE_EDITOR',
        message: 'Vui lòng mở một file mã nguồn trong Editor trước khi gửi câu hỏi.',
      };
    }

    const document = editor.document;
    const relativePath = this.normalizeRelativePath(
      vscode.workspace.asRelativePath(document.uri, false),
      document.uri
    );
    const { code, scopeMode, startLine, endLine, selectionRange } =
      this.extractCodeScope(editor);
    const collectDiags = options.autoCollectDiagnostics !== false;
    const diagnostics = collectDiags
      ? this.collectDiagnostics(document.uri, relativePath)
      : [];

    return {
      ok: true,
      data: {
        code,
        language: document.languageId,
        diagnostics,
        file_context: {
          relative_path: relativePath,
          scope_mode: scopeMode,
          start_line: startLine,
          end_line: endLine,
          document_version: document.version,
        },
        selectionRange,
      },
    };
  }

  public async collectSmart(options: SmartCollectOptions = {}): Promise<CollectContextResult> {
    const base = this.collect({ autoCollectDiagnostics: options.autoCollectDiagnostics });
    if (!base.ok) {
      return base;
    }

    const editor = vscode.window.activeTextEditor;
    if (!editor) {
      return base;
    }

    const document = editor.document;
    const maxCodeLines = options.maxCodeLines ?? DEFAULT_MAX_CODE_LINES;
    const stackFrames = parseStackTraceLocations(options.terminalLog);
    const relativePath = base.data.file_context.relative_path;

    let { code, diagnostics, file_context: fileContext, selectionRange } = base.data;
    const anchorLine = this.findAnchorLine(document, relativePath, diagnostics, stackFrames);
    const effectiveAnchorLine = anchorLine ?? editor.selection.active.line + 1;

    // Layer 1: Auto-focus large files (> maxCodeLines) around the enclosing symbol / error or cursor line
    if (
      fileContext.scope_mode === 'ACTIVE_FILE' &&
      document.lineCount > maxCodeLines
    ) {
      const enclosing = await this.findEnclosingSymbolRange(document.uri, effectiveAnchorLine);
      const focused = computeFocusedWindow(
        document.lineCount,
        effectiveAnchorLine,
        maxCodeLines,
        enclosing?.startLine,
        enclosing?.endLine
      );
      const range = new vscode.Range(
        new vscode.Position(focused.startLine - 1, 0),
        document.lineAt(focused.endLine - 1).range.end
      );
      code = document.getText(range);
      selectionRange = range;
      fileContext = {
        ...fileContext,
        scope_mode: 'SELECTION',
        start_line: focused.startLine,
        end_line: focused.endLine,
      };
    }

    const relatedContexts =
      options.enableRelatedContexts !== false
        ? await this.collectRelatedContexts({
            document,
            primaryRelativePath: relativePath,
            primaryStartLine: fileContext.start_line,
            primaryEndLine: fileContext.end_line,
            primaryCode: code,
            anchorLine: effectiveAnchorLine,
            stackFrames,
          })
        : [];

    return {
      ok: true,
      data: {
        code,
        language: base.data.language,
        diagnostics,
        file_context: fileContext,
        selectionRange,
        related_contexts: relatedContexts,
      },
    };
  }

  public getPreview(options: CollectOptions = {}): ContextPreview | null {
    const editor = vscode.window.activeTextEditor;
    if (!editor) {
      return null;
    }

    const document = editor.document;
    const relativePath = this.normalizeRelativePath(
      vscode.workspace.asRelativePath(document.uri, false),
      document.uri
    );
    const { code, scopeMode, startLine, endLine } = this.extractCodeScope(editor);
    const collectDiags = options.autoCollectDiagnostics !== false;
    const errorCount = collectDiags
      ? vscode.languages
          .getDiagnostics(document.uri)
          .filter((d) => d.severity === vscode.DiagnosticSeverity.Error).length
      : 0;

    return {
      relative_path: relativePath,
      scope_mode: scopeMode,
      start_line: startLine,
      end_line: endLine,
      document_version: document.version,
      language: document.languageId,
      error_count: errorCount,
      line_count: code.split(/\r?\n/).length,
    };
  }

  private findAnchorLine(
    document: vscode.TextDocument,
    relativePath: string,
    diagnostics: DiagnosticItem[],
    stackFrames: StackTraceLocation[]
  ): number | null {
    const errorDiag = diagnostics.find((d) => d.severity === 'Error');
    if (errorDiag?.start_line) {
      return errorDiag.start_line;
    }
    if (diagnostics[0]?.start_line) {
      return diagnostics[0].start_line;
    }
    const baseName = path.basename(document.uri.fsPath || relativePath).toLowerCase();
    const normRel = relativePath.replace(/\\/g, '/').toLowerCase();
    for (let i = stackFrames.length - 1; i >= 0; i--) {
      const frame = stackFrames[i];
      const frameNorm = frame.filePath.replace(/\\/g, '/').toLowerCase();
      if (frameNorm.endsWith(normRel) || path.basename(frameNorm) === baseName) {
        if (frame.line >= 1 && frame.line <= document.lineCount) {
          return frame.line;
        }
      }
    }
    return null;
  }

  private async findEnclosingSymbolRange(
    uri: vscode.Uri,
    line1Based: number
  ): Promise<{ startLine: number; endLine: number } | null> {
    try {
      const symbols = await vscode.commands.executeCommand<
        Array<vscode.DocumentSymbol | vscode.SymbolInformation> | undefined
      >('vscode.executeDocumentSymbolProvider', uri);
      if (!symbols || symbols.length === 0) {
        return null;
      }

      const targetLine0 = line1Based - 1;
      let best: { startLine: number; endLine: number } | null = null;

      const visit = (item: vscode.DocumentSymbol | vscode.SymbolInformation) => {
        const range = 'range' in item ? item.range : item.location.range;
        if (range.start.line <= targetLine0 && targetLine0 <= range.end.line) {
          const span = range.end.line - range.start.line;
          if (!best || span < best.endLine - best.startLine) {
            best = { startLine: range.start.line + 1, endLine: range.end.line + 1 };
          }
        }
        if ('children' in item && Array.isArray(item.children)) {
          for (const child of item.children) {
            visit(child);
          }
        }
      };

      for (const sym of symbols) {
        visit(sym);
      }
      return best;
    } catch {
      return null;
    }
  }

  private async collectRelatedContexts(params: {
    document: vscode.TextDocument;
    primaryRelativePath: string;
    primaryStartLine: number;
    primaryEndLine: number;
    primaryCode: string;
    anchorLine: number;
    stackFrames: StackTraceLocation[];
  }): Promise<RelatedCodeContext[]> {
    const {
      document,
      primaryRelativePath,
      primaryStartLine,
      primaryEndLine,
      primaryCode,
      anchorLine,
      stackFrames,
    } = params;

    const results: RelatedCodeContext[] = [];
    let totalLines = 0;

    const overlapsExisting = (relPath: string, start: number, end: number): boolean => {
      if (
        relPath === primaryRelativePath &&
        start >= primaryStartLine &&
        end <= primaryEndLine
      ) {
        return true;
      }
      return results.some(
        (item) =>
          item.relative_path === relPath &&
          !(end < item.start_line || start > item.end_line)
      );
    };

    const tryAdd = (
      relPath: string,
      startLine: number,
      endLine: number,
      reason: string,
      rawCode: string
    ): boolean => {
      if (results.length >= MAX_RELATED_CONTEXTS || totalLines >= MAX_TOTAL_RELATED_LINES) {
        return false;
      }
      if (!rawCode.trim() || overlapsExisting(relPath, startLine, endLine)) {
        return false;
      }
      const lineCount = endLine - startLine + 1;
      if (totalLines + lineCount > MAX_TOTAL_RELATED_LINES) {
        return false;
      }
      results.push({
        relative_path: relPath,
        start_line: startLine,
        end_line: endLine,
        reason,
        code: redactSecrets(rawCode),
      });
      totalLines += lineCount;
      return true;
    };

    // 1. File header / imports when primary window does not start at line 1
    if (primaryStartLine > 1) {
      const headerEnd = Math.min(MAX_HEADER_LINES, primaryStartLine - 1);
      if (headerEnd >= 1) {
        const headerRange = new vscode.Range(
          new vscode.Position(0, 0),
          document.lineAt(headerEnd - 1).range.end
        );
        tryAdd(primaryRelativePath, 1, headerEnd, 'file_header', document.getText(headerRange));
      }
    }

    // 2. LSP Definition lookup (Hop 1: File A -> File B / distant line, Hop 2: File B -> File C)
    interface ExpandedDef {
      doc: vscode.TextDocument;
      startLine: number;
      code: string;
    }

    const expandDefinitionsFrom = async (
      sourceDoc: vscode.TextDocument,
      sourceStartLine: number,
      sourceCode: string,
      sourceAnchorRelIdx: number,
      maxCandidates: number,
      reasonPrefix: string
    ): Promise<ExpandedDef[]> => {
      const added: ExpandedDef[] = [];
      const lines = sourceCode.split(/\r?\n/);
      const candidates = extractCandidateIdentifiers(lines, sourceAnchorRelIdx, maxCandidates);

      for (const candidate of candidates) {
        if (results.length >= MAX_RELATED_CONTEXTS || totalLines >= MAX_TOTAL_RELATED_LINES) {
          break;
        }
        const docLine0 = sourceStartLine - 1 + candidate.relLine;
        if (docLine0 < 0 || docLine0 >= sourceDoc.lineCount) {
          continue;
        }
        try {
          const defs = await vscode.commands.executeCommand<
            Array<vscode.Location | vscode.LocationLink> | undefined
          >(
            'vscode.executeDefinitionProvider',
            sourceDoc.uri,
            new vscode.Position(docLine0, candidate.character)
          );
          if (!defs || defs.length === 0) {
            continue;
          }
          const first = defs[0];
          const targetUri = 'targetUri' in first ? first.targetUri : first.uri;
          const targetRange = 'targetRange' in first ? first.targetRange : first.range;
          if (!this.isWorkspaceDocumentUri(targetUri, document.uri)) {
            continue;
          }
          const targetDoc =
            targetUri.toString() === document.uri.toString()
              ? document
              : targetUri.toString() === sourceDoc.uri.toString()
                ? sourceDoc
                : await vscode.workspace.openTextDocument(targetUri);
          const targetRelPath = this.normalizeRelativePath(
            vscode.workspace.asRelativePath(targetUri, false),
            targetUri
          );
          const defLine1 = targetRange.start.line + 1;
          const enclosing = await this.findEnclosingSymbolRange(targetUri, defLine1);
          const window =
            enclosing && enclosing.endLine - enclosing.startLine + 1 <= MAX_SINGLE_RELATED_LINES
              ? enclosing
              : {
                  startLine: Math.max(1, defLine1 - 2),
                  endLine: Math.min(targetDoc.lineCount, defLine1 + 25),
                };
          const sliceRange = new vscode.Range(
            new vscode.Position(window.startLine - 1, 0),
            targetDoc.lineAt(window.endLine - 1).range.end
          );
          const snippet = targetDoc.getText(sliceRange);
          if (
            tryAdd(
              targetRelPath,
              window.startLine,
              window.endLine,
              `${reasonPrefix}${candidate.name}`,
              snippet
            )
          ) {
            added.push({ doc: targetDoc, startLine: window.startLine, code: snippet });
          }
        } catch {
          // Ignore LSP errors for individual symbols
        }
      }
      return added;
    };

    const anchorRelIdx = Math.max(0, anchorLine - primaryStartLine);
    const hop1Defs = await expandDefinitionsFrom(
      document,
      primaryStartLine,
      primaryCode,
      anchorRelIdx,
      16,
      'definition_of:'
    );

    // Hop 2 (B -> C): follow definitions referenced inside Hop-1 definitions
    for (const hop1 of hop1Defs.slice(0, MAX_HOP2_SOURCES)) {
      if (results.length >= MAX_RELATED_CONTEXTS || totalLines >= MAX_TOTAL_RELATED_LINES) {
        break;
      }
      await expandDefinitionsFrom(
        hop1.doc,
        hop1.startLine,
        hop1.code,
        0,
        14,
        'hop2_definition_of:'
      );
      // Fallback: if File B imports File C directly and LSP didn't resolve Hop 2, pull File C via local import
      const hop1Imports = parseLocalImportModules(hop1.doc.getText());
      for (const modName of hop1Imports.slice(0, 3)) {
        if (results.length >= MAX_RELATED_CONTEXTS || totalLines >= MAX_TOTAL_RELATED_LINES) {
          break;
        }
        const modBase = modName.replace(/^\.+/, '').split(/[./\\]/).pop() || '';
        if (!modBase) {
          continue;
        }
        const targetUri = await this.resolveWorkspaceModuleUri(modBase, hop1.doc.uri, document.uri);
        if (!targetUri || targetUri.toString() === hop1.doc.uri.toString()) {
          continue;
        }
        try {
          const targetDoc = await vscode.workspace.openTextDocument(targetUri);
          const targetRelPath = this.normalizeRelativePath(
            vscode.workspace.asRelativePath(targetUri, false),
            targetUri
          );
          const endLine = Math.min(targetDoc.lineCount, MAX_SINGLE_RELATED_LINES);
          const sliceRange = new vscode.Range(
            new vscode.Position(0, 0),
            targetDoc.lineAt(endLine - 1).range.end
          );
          tryAdd(
            targetRelPath,
            1,
            endLine,
            `hop2_import_of:${modName}`,
            targetDoc.getText(sliceRange)
          );
        } catch {
          // Ignore unreadable imported file
        }
      }
    }

    // 3. Workspace stack-trace frames from terminal_log
    for (let i = stackFrames.length - 1; i >= 0; i--) {
      if (results.length >= MAX_RELATED_CONTEXTS || totalLines >= MAX_TOTAL_RELATED_LINES) {
        break;
      }
      const frame = stackFrames[i];
      const targetUri = await this.resolveWorkspaceFrameUri(frame.filePath, document.uri);
      if (!targetUri) {
        continue;
      }
      try {
        const targetDoc =
          targetUri.toString() === document.uri.toString()
            ? document
            : await vscode.workspace.openTextDocument(targetUri);
        if (frame.line < 1 || frame.line > targetDoc.lineCount) {
          continue;
        }
        const targetRelPath = this.normalizeRelativePath(
          vscode.workspace.asRelativePath(targetUri, false),
          targetUri
        );
        const startLine = Math.max(1, frame.line - 12);
        const endLine = Math.min(targetDoc.lineCount, frame.line + 12);
        const sliceRange = new vscode.Range(
          new vscode.Position(startLine - 1, 0),
          targetDoc.lineAt(endLine - 1).range.end
        );
        tryAdd(targetRelPath, startLine, endLine, 'stack_frame', targetDoc.getText(sliceRange));
      } catch {
        // Ignore unreadable stack frame files
      }
    }

    return results;
  }

  private isWorkspaceDocumentUri(targetUri: vscode.Uri, activeUri: vscode.Uri): boolean {
    if (targetUri.toString() === activeUri.toString()) {
      return true;
    }
    if (targetUri.scheme !== 'file') {
      return false;
    }
    const folder = vscode.workspace.getWorkspaceFolder(targetUri);
    if (!folder) {
      return false;
    }
    const parts = targetUri.fsPath.split(/[/\\]+/).map((p) => p.toLowerCase());
    return !parts.some((p) => IGNORED_PATH_SEGMENTS.has(p));
  }

  private async resolveWorkspaceModuleUri(
    moduleBaseName: string,
    fromUri: vscode.Uri,
    activeUri: vscode.Uri
  ): Promise<vscode.Uri | null> {
    if (!moduleBaseName || !vscode.workspace.findFiles) {
      return null;
    }
    const dir = path.dirname(fromUri.fsPath || '');
    for (const ext of ['.py', '.ts', '.tsx', '.js', '.jsx', '.java', '.cpp', '.h']) {
      if (dir) {
        const sibling = vscode.Uri.file(path.join(dir, `${moduleBaseName}${ext}`));
        try {
          await vscode.workspace.fs.stat(sibling);
          if (this.isWorkspaceDocumentUri(sibling, activeUri)) {
            return sibling;
          }
        } catch {
          // try next extension
        }
      }
    }
    try {
      const matches = await vscode.workspace.findFiles(
        `**/${moduleBaseName}.{py,ts,tsx,js,jsx,java,cpp,h}`,
        '**/{node_modules,.venv,venv,.git,__pycache__}/**',
        2
      );
      return matches.find((uri) => this.isWorkspaceDocumentUri(uri, activeUri)) ?? null;
    } catch {
      return null;
    }
  }

  private async resolveWorkspaceFrameUri(
    framePath: string,
    activeUri: vscode.Uri
  ): Promise<vscode.Uri | null> {
    const cleaned = framePath.trim();
    if (!cleaned) {
      return null;
    }
    if (path.isAbsolute(cleaned) || path.win32.isAbsolute(cleaned)) {
      const candidate = vscode.Uri.file(cleaned);
      return this.isWorkspaceDocumentUri(candidate, activeUri) ? candidate : null;
    }
    const baseName = path.basename(cleaned);
    if (!baseName) {
      return null;
    }
    try {
      const matches = await vscode.workspace.findFiles(
        `**/${baseName}`,
        '**/{node_modules,.venv,venv,.git,__pycache__}/**',
        3
      );
      if (matches.length === 0) {
        return null;
      }
      const normFrame = cleaned.replace(/\\/g, '/').toLowerCase();
      const exact = matches.find((uri) =>
        uri.fsPath.replace(/\\/g, '/').toLowerCase().endsWith(normFrame)
      );
      return exact ?? matches[0];
    } catch {
      return null;
    }
  }

  private extractCodeScope(editor: vscode.TextEditor): {
    code: string;
    scopeMode: ScopeMode;
    startLine: number;
    endLine: number;
    selectionRange: vscode.Range | null;
  } {
    const document = editor.document;
    const selection = editor.selection;

    if (!selection.isEmpty) {
      const range = new vscode.Range(selection.start, selection.end);
      return {
        code: document.getText(range),
        scopeMode: 'SELECTION',
        startLine: selection.start.line + 1,
        endLine: selection.end.line + 1,
        selectionRange: range,
      };
    }

    return {
      code: document.getText(),
      scopeMode: 'ACTIVE_FILE',
      startLine: 1,
      endLine: document.lineCount,
      selectionRange: null,
    };
  }

  private collectDiagnostics(
    uri: vscode.Uri,
    relativePath: string
  ): DiagnosticItem[] {
    return vscode.languages
      .getDiagnostics(uri)
      .slice()
      .sort((a, b) => a.severity - b.severity || a.range.start.line - b.range.start.line)
      .slice(0, 50)
      .map((diag) => ({
        message: diag.message,
        severity: this.mapSeverity(diag.severity),
        file: relativePath,
        start_line: diag.range.start.line + 1,
        start_column: diag.range.start.character + 1,
        end_line: diag.range.end.line + 1,
        end_column: diag.range.end.character + 1,
        code: this.extractDiagnosticCode(diag.code),
        source: diag.source ?? 'IDE',
      }));
  }

  private mapSeverity(severity: vscode.DiagnosticSeverity): DiagnosticSeverityLabel {
    switch (severity) {
      case vscode.DiagnosticSeverity.Error:
        return 'Error';
      case vscode.DiagnosticSeverity.Warning:
        return 'Warning';
      case vscode.DiagnosticSeverity.Information:
        return 'Information';
      case vscode.DiagnosticSeverity.Hint:
        return 'Hint';
      default:
        return 'Error';
    }
  }

  private extractDiagnosticCode(
    code: vscode.Diagnostic['code']
  ): string | number | null {
    if (code === undefined || code === null) {
      return null;
    }
    if (typeof code === 'string' || typeof code === 'number') {
      return code;
    }
    if (typeof code === 'object' && 'value' in code) {
      return code.value;
    }
    return null;
  }

  private normalizeRelativePath(rawPath: string, uri: vscode.Uri): string {
    const trimmed = (rawPath || '').trim();
    const isAbsolute =
      path.isAbsolute(trimmed) ||
      path.win32.isAbsolute(trimmed) ||
      /^[A-Za-z]:[/\\]/.test(trimmed);
    if (!trimmed || isAbsolute || trimmed.split(/[/\\]/).includes('..')) {
      const fallback = path.basename(uri.fsPath || uri.path || trimmed || 'untitled.txt');
      return fallback || 'untitled.txt';
    }
    return trimmed.replace(/\\/g, '/');
  }
}
