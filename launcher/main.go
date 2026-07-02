package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"syscall"
	"time"
	"unsafe"
)

const (
	createNoWindow = 0x08000000
	mbIconError    = 0x00000010
	mbOK           = 0x00000000
)

var (
	user32          = syscall.NewLazyDLL("user32.dll")
	messageBoxWProc = user32.NewProc("MessageBoxW")
)

func utf16Ptr(value string) *uint16 {
	pointer, _ := syscall.UTF16PtrFromString(value)
	return pointer
}

func messageBox(title, message string, flags uintptr) {
	_, _, _ = messageBoxWProc.Call(
		0,
		uintptr(unsafe.Pointer(utf16Ptr(message))),
		uintptr(unsafe.Pointer(utf16Ptr(title))),
		flags,
	)
}

func hiddenCommand(name string, args ...string) *exec.Cmd {
	command := exec.Command(name, args...)
	command.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: createNoWindow}
	return command
}

func ollamaReady() bool {
	client := http.Client{Timeout: 900 * time.Millisecond}
	response, err := client.Get("http://127.0.0.1:11434/api/tags")
	if err != nil {
		return false
	}
	_ = response.Body.Close()
	return response.StatusCode >= 200 && response.StatusCode < 500
}

func findOllama() string {
	candidates := []string{
		filepath.Join(os.Getenv("LOCALAPPDATA"), "Programs", "Ollama", "ollama.exe"),
		"ollama.exe",
	}
	for _, candidate := range candidates {
		if filepath.IsAbs(candidate) {
			if _, err := os.Stat(candidate); err != nil {
				continue
			}
		}
		return candidate
	}
	return ""
}

func ownedPidPath() string {
	return filepath.Join(os.Getenv("LOCALAPPDATA"), "B93", "ToriiLocal", "runtime", "ollama-owned.pid")
}

func startOwnedOllama() (*exec.Cmd, bool) {
	if ollamaReady() {
		return nil, false
	}
	executable := findOllama()
	if executable == "" {
		return nil, false
	}
	command := hiddenCommand(executable, "serve")
	if err := command.Start(); err != nil {
		return nil, false
	}
	pidFile := ownedPidPath()
	_ = os.MkdirAll(filepath.Dir(pidFile), 0o755)
	_ = os.WriteFile(pidFile, []byte(strconv.Itoa(command.Process.Pid)), 0o600)
	for attempt := 0; attempt < 40; attempt++ {
		time.Sleep(250 * time.Millisecond)
		if ollamaReady() {
			return command, true
		}
		if command.ProcessState != nil && command.ProcessState.Exited() {
			break
		}
	}
	return command, true
}

func stopOwnedOllama(command *exec.Cmd, owned bool) {
	defer os.Remove(ownedPidPath())
	if !owned || command == nil || command.Process == nil {
		return
	}
	pid := strconv.Itoa(command.Process.Pid)
	killer := hiddenCommand("taskkill.exe", "/PID", pid, "/T", "/F")
	_ = killer.Run()
	_ = command.Process.Kill()
	_, _ = command.Process.Wait()
}

func stopOllamaSetting() bool {
	path := filepath.Join(os.Getenv("LOCALAPPDATA"), "B93", "ToriiLocal", "settings-v1.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return true
	}
	var settings map[string]any
	if json.Unmarshal(data, &settings) != nil {
		return true
	}
	value, ok := settings["stop_ollama_on_exit"]
	if !ok {
		return true
	}
	flag, ok := value.(bool)
	return !ok || flag
}

func stopAllOllama() {
	_ = hiddenCommand("taskkill.exe", "/IM", "ollama.exe", "/T", "/F").Run()
	_ = os.Remove(ownedPidPath())
}

func main() {
	executable, err := os.Executable()
	if err != nil {
		messageBox("Torii Kado", "Torii Kado could not determine its installation folder.", mbOK|mbIconError)
		return
	}
	root := filepath.Dir(executable)
	pythonw := filepath.Join(root, ".venv", "Scripts", "pythonw.exe")
	if _, err := os.Stat(pythonw); err != nil {
		messageBox(
			"Torii Kado installation incomplete",
			"The private application runtime is missing. Re-run the Torii Kado installer and choose Repair.\n\nMissing file:\n"+pythonw,
			mbOK|mbIconError,
		)
		return
	}

	ollamaCommand, ollamaOwned := startOwnedOllama()
	defer func() {
		if stopOllamaSetting() {
			stopAllOllama()
			return
		}
		stopOwnedOllama(ollamaCommand, ollamaOwned)
	}()

	command := hiddenCommand(pythonw, filepath.Join(root, "main.py"))
	command.Dir = root
	if err := command.Run(); err != nil {
		messageBox(
			"Torii Kado closed unexpectedly",
			fmt.Sprintf("Torii Kado exited with an error. Open Diagnostics or the log folder for details.\n\n%v", err),
			mbOK|mbIconError,
		)
	}
}
