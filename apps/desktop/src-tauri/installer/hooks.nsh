; Branding for the NSIS installer. Tauri includes this file before its pages.
; Segoe UI at 8 points keeps the dialog units, and so the layout, of the default font.

!include nsDialogs.nsh
!include WinMessages.nsh

SetFont "Segoe UI" 8

!define MUI_HEADERIMAGE_RIGHT
!define MUI_WELCOMEPAGE_TITLE "Welcome to Nebulith"
!define MUI_PAGE_CUSTOMFUNCTION_SHOW NebulithWelcomeShow

!define NEBULITH_CREDIT "Developed by Dharmendra Verma @ Aerota Inc."
!define NEBULITH_MUTED "6B6880"

!macro NebulithTitleFont HANDLE
  Push $0
  CreateFont $0 "Segoe UI Semibold" 15 600
  SendMessage ${HANDLE} ${WM_SETFONT} $0 1
  Pop $0
!macroend

!macro NebulithCredit
  Push $0
  ${NSD_CreateLabel} 120u 170u 195u 20u "${NEBULITH_CREDIT}$\r$\n${COPYRIGHT}"
  Pop $0
  SetCtlColors $0 "${NEBULITH_MUTED}" "${MUI_BGCOLOR}"
  Pop $0
!macroend

; Inserted after Tauri's defines, so VERSION and COPYRIGHT are known here.
!macro NSIS_HOOK_PREFINISHPAGE
  !define MUI_FINISHPAGE_TITLE "Nebulith is ready"
  !define MUI_PAGE_CUSTOMFUNCTION_SHOW NebulithFinishShow
  !insertmacro MUI_FINISHPAGE_INTERFACE

  Function NebulithWelcomeShow
    !insertmacro NebulithTitleFont $mui.WelcomePage.Title
    ${NSD_SetText} $mui.WelcomePage.Text "Train and fine-tune large language models on your own data and hardware.$\r$\n$\r$\nSetup will install Nebulith ${VERSION} on this computer. Close Nebulith if it is running.$\r$\n$\r$\nClick Next to continue."
    !insertmacro NebulithCredit
  FunctionEnd

  Function NebulithFinishShow
    !insertmacro NebulithTitleFont $mui.FinishPage.Title
    !insertmacro NebulithCredit
  FunctionEnd
!macroend
