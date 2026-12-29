import * as path from 'path';
import * as vscode from 'vscode';
import { CodeLocation, RootCauseAnalysis } from '../types/contract';

/**
 * Manages 2-color VS Code Editor highlights for Root Cause Analysis:
 * - Red: [SYMPTOM / CRASH SITE]
 * - Amber/Gold: [ROOT CAUSE]
 * Also supports jumping directly to any highlighted line across workspace files.
 */
export class EditorHighlightManager implements vscode.Disposable {
  private readonly crashDecoration: vscode.TextEditorDecorationType;
  private readonly rootCauseDecoration: vscode.TextEditorDecorationType;
  private currentAnalysis: RootCauseAnalysis | null = null;

  constructor() {
    this.crashDecoration = vscode.window.createTextEditorDecorationType({
      isWholeLine: true,
      backgroundColor: 'rgba(244, 67, 54, 0.16)',
      border: '0 0 0 3px solid #f44336',
      overviewRulerColor: '#f44336',
      overviewRulerLane: vscode.OverviewRulerLane.Right,
      after: {
        contentText: '  ← [CRASH SITE]',
        color: '#ff8a80',
        fontStyle: 'italic',
      },
    });

    this.rootCauseDecoration = vscode.window.createTextEditorDecorationType({
      isWholeLine: true,
      backgroundColor: 'rgba(255, 193, 7, 0.20)',
      border: '0 0 0 3px solid #ffb300',
      overviewRulerColor: '#ffb300',
      overviewRulerLane: vscode.OverviewRulerLane.Right,
      after: {
        contentText: '  ← [ROOT CAUSE]',
        color: '#ffd54f',
        fontStyle: 'italic',
      },
    });
  }

  public apply(analysis: RootCauseAnalysis | null): void {
    this.currentAnalysis = analysis;
    this.refreshVisibleEditors();
  }

  public clear(): void {
    this.currentAnalysis = null;
    for (const editor of vscode.window.visibleTextEditors) {
      editor.setDecorations(this.crashDecoration, []);
      editor.setDecorations(this.rootCauseDecoration, []);
    }
  }

  public refreshVisibleEditors(): void {
    for (const editor of vscode.window.visibleTextEditors) {
      this.applyToEditor(editor);
    }
  }

  public async jumpToLocation(location: CodeLocation): Promise<void> {
    const uri = await this.resolveLocationUri(location.relative_path);
    if (!uri) {
      void vscode.window.showWarningMessage(
        `Không tìm thấy file "${location.relative_path}" trong workspace hiện tại.`
      );
      return;
    }

    const doc = await vscode.workspace.openTextDocument(uri);
    const editor = await vscode.window.showTextDocument(doc, { preview: false });
    const startIdx = Math.min(Math.max(0, location.start_line - 1), Math.max(0, doc.lineCount - 1));
    const endIdx = Math.min(Math.max(startIdx, location.end_line - 1), Math.max(0, doc.lineCount - 1));
    const range = new vscode.Range(
      new vscode.Position(startIdx, 0),
      doc.lineAt(endIdx).range.end
    );
    editor.selection = new vscode.Selection(range.start, range.start);
    editor.revealRange(range, vscode.TextEditorRevealType.InCenter);
    this.applyToEditor(editor);
  }

  public dispose(): void {
    this.clear();
    this.crashDecoration.dispose();
    this.rootCauseDecoration.dispose();
  }

  private applyToEditor(editor: vscode.TextEditor): void {
    const rca = this.currentAnalysis;
    if (!rca) {
      editor.setDecorations(this.crashDecoration, []);
      editor.setDecorations(this.rootCauseDecoration, []);
      return;
    }

    const crashOptions: vscode.DecorationOptions[] = [];
    const rootOptions: vscode.DecorationOptions[] = [];

    if (rca.crash_site && this.matchesEditor(editor, rca.crash_site.relative_path)) {
      const range = this.toClampedRange(editor.document, rca.crash_site);
      const hover = new vscode.MarkdownString();
      hover.appendMarkdown('**[SYMPTOM / CRASH SITE]**\n\n');
      if (rca.crash_site.symbol) {
        hover.appendMarkdown(`- Symbol: \`${rca.crash_site.symbol}\`\n`);
      }
      if (rca.crash_site.summary) {
        hover.appendMarkdown(`- ${rca.crash_site.summary}\n`);
      }
      crashOptions.push({ range, hoverMessage: hover });
    }

    if (rca.root_cause && this.matchesEditor(editor, rca.root_cause.relative_path)) {
      const range = this.toClampedRange(editor.document, rca.root_cause);
      const hover = new vscode.MarkdownString();
      hover.appendMarkdown('**[ROOT CAUSE]**\n\n');
      if (rca.root_cause.symbol) {
        hover.appendMarkdown(`- Symbol: \`${rca.root_cause.symbol}\`\n`);
      }
      if (rca.root_cause.summary) {
        hover.appendMarkdown(`- ${rca.root_cause.summary}\n`);
      }
      if (rca.data_flow_trace && rca.data_flow_trace.length > 0) {
        hover.appendMarkdown('\n**Data-Flow Trace:**\n');
        for (const step of rca.data_flow_trace) {
          hover.appendMarkdown(`- ${step}\n`);
        }
      }
      rootOptions.push({ range, hoverMessage: hover });
    }

    editor.setDecorations(this.crashDecoration, crashOptions);
    editor.setDecorations(this.rootCauseDecoration, rootOptions);
  }

  private matchesEditor(editor: vscode.TextEditor, relativePath: string): boolean {
    const target = relativePath.replace(/\\/g, '/').trim().toLowerCase();
    if (!target) {
      return false;
    }
    const editorRel = vscode.workspace
      .asRelativePath(editor.document.uri, false)
      .replace(/\\/g, '/')
      .trim()
      .toLowerCase();
    const editorBase = path.basename(editor.document.uri.fsPath || editor.document.uri.path).toLowerCase();
    return editorRel === target || editorRel.endsWith(`/${target}`) || editorBase === path.basename(target);
  }

  private toClampedRange(document: vscode.TextDocument, loc: CodeLocation): vscode.Range {
    const maxLine = Math.max(0, document.lineCount - 1);
    const startIdx = Math.min(Math.max(0, loc.start_line - 1), maxLine);
    const endIdx = Math.min(Math.max(startIdx, loc.end_line - 1), maxLine);
    return new vscode.Range(
      new vscode.Position(startIdx, 0),
      document.lineAt(endIdx).range.end
    );
  }

  private async resolveLocationUri(relativePath: string): Promise<vscode.Uri | null> {
    const active = vscode.window.activeTextEditor;
    if (active && this.matchesEditor(active, relativePath)) {
      return active.document.uri;
    }
    const clean = relativePath.replace(/\\/g, '/').replace(/^\/+/, '');
    const folders = vscode.workspace.workspaceFolders ?? [];
    for (const folder of folders) {
      const candidate = vscode.Uri.joinPath(folder.uri, ...clean.split('/'));
      try {
        await vscode.workspace.fs.stat(candidate);
        return candidate;
      } catch {
        // continue
      }
    }
    const baseName = path.basename(clean);
    if (!baseName) {
      return null;
    }
    const matches = await vscode.workspace.findFiles(
      `**/${baseName}`,
      '**/{node_modules,.venv,venv,.git,__pycache__}/**',
      3
    );
    return matches[0] ?? null;
  }
}
