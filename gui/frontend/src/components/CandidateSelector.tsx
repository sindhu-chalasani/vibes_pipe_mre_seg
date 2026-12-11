import { useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { deletePseudoGt, postSetPseudoGt } from '../api/client'
import { useSubjects } from '../hooks/useSubjects'

interface Props {
  subjectId: string
  selectedSample: number | null
  onExportSuccess: (path: string) => void
  onExportError: (msg: string) => void
}

// Samples are 0-based in the API and shown 1-based ("Sample 1") everywhere in the UI.
export function CandidateSelector({ subjectId, selectedSample, onExportSuccess, onExportError }: Props) {
  const [busy, setBusy] = useState<'export' | 'undo' | null>(null)
  const queryClient = useQueryClient()
  const { data: subjects } = useSubjects()
  const current = subjects?.find(s => s.id === subjectId)?.pseudo_gt ?? null
  const currentSample = current?.sample_index

  function refresh() {
    queryClient.invalidateQueries({ queryKey: ['subjects'] })
    queryClient.invalidateQueries({ queryKey: ['subject', subjectId] })
  }

  async function handleExport() {
    if (selectedSample === null) return
    setBusy('export')
    try {
      const result = await postSetPseudoGt(subjectId, selectedSample)
      onExportSuccess(result.written_path)
      refresh()
    } catch (e) {
      onExportError(e instanceof Error ? e.message : 'Export failed')
    } finally {
      setBusy(null)
    }
  }

  async function handleUndo() {
    setBusy('undo')
    try {
      await deletePseudoGt(subjectId)
      refresh()
    } catch (e) {
      onExportError(e instanceof Error ? e.message : 'Undo failed')
    } finally {
      setBusy(null)
    }
  }

  const alreadyExported = selectedSample !== null && current !== null && currentSample === selectedSample
  const canExport = selectedSample !== null && busy === null && !alreadyExported

  return (
    <div className="flex items-center gap-3">
      <span className="text-sm text-gray-400">
        {selectedSample !== null
          ? <><span className="text-amber-300 font-bold">Sample {selectedSample + 1}</span> selected</>
          : 'Click a sample column or bar to select'}
      </span>
      <button
        onClick={handleExport}
        disabled={!canExport}
        className={`px-4 py-1.5 rounded-lg text-sm font-bold transition-all
          ${canExport
            ? 'bg-emerald-600 hover:bg-emerald-500 text-white cursor-pointer'
            : 'bg-gray-800 text-gray-600 cursor-not-allowed'}`}
      >
        {busy === 'export' ? (
          <span className="flex items-center gap-2">
            <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24" fill="none">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4l3-3-3-3v4a8 8 0 00-8 8h4z" />
            </svg>
            Exporting…
          </span>
        ) : current !== null && !alreadyExported ? 'Replace Pseudo-GT' : 'Export as Pseudo-GT'}
      </button>
      {current !== null && (
        <span className="flex items-center gap-2 text-sm">
          <span className="text-emerald-400">
            ✓ Exported{currentSample !== undefined ? `: Sample ${currentSample + 1}` : ''}
          </span>
          <button
            onClick={handleUndo}
            disabled={busy !== null}
            className="px-2 py-1 rounded text-xs text-gray-300 border border-gray-700 hover:bg-gray-800 disabled:opacity-50"
            title="Delete the exported pseudo_mask.mat for this subject"
          >
            {busy === 'undo' ? 'Removing…' : 'Undo'}
          </button>
        </span>
      )}
    </div>
  )
}
