{{- define "nebulith.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "nebulith.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else if contains (include "nebulith.name" .) .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name (include "nebulith.name" .) | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}

{{- define "nebulith.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{ include "nebulith.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{- define "nebulith.selectorLabels" -}}
app.kubernetes.io/name: {{ include "nebulith.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "nebulith.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "nebulith.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{- define "nebulith.databaseSecret" -}}
{{- default (printf "%s-database" (include "nebulith.fullname" .)) .Values.database.existingSecret }}
{{- end }}

{{- define "nebulith.claimName" -}}
{{- default (printf "%s-data" (include "nebulith.fullname" .)) .Values.persistence.existingClaim }}
{{- end }}
