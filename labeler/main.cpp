#include "audio.h"
#include <QtConcurrent/QtConcurrentRun>
#include <windows.h>

struct Project {
    QString dir,speaker,progress;
    QVector<Clip> clips;
    void load(QString base,QString sessions) {
        QDir root(base);
        if(root.exists("raw") && QFileInfo(root.filePath("raw")).isDir()) root.cd("raw");
        dir=root.absolutePath();
        QDir().mkpath(sessions);
        progress=sessions+"/"+QCryptographicHash::hash(dir.toLower().toUtf8(),QCryptographicHash::Sha256).toHex()+".json";
        QMap<QString,QPair<QString,QString>> labels;
        QFile f(root.filePath("esd.list"));
        if(!f.exists() && root.dirName().compare("raw",Qt::CaseInsensitive)==0)
            f.setFileName(root.filePath("../esd.list"));
        if (f.open(QIODevice::ReadOnly)) {
            QTextStream stream(&f);stream.setCodec("UTF-8");
            while(!stream.atEnd()){
                auto line=stream.readLine().split('|');
                if(line.size()!=4 || line[2]!="JP")continue;
                if(!speaker.isEmpty() && speaker!=line[1]) throw QString("请按说话人分别打开单角色数据集");
                speaker=line[1];
                auto name=QDir::fromNativeSeparators(line[0]);
                if(name.startsWith("raw/"))name.remove(0,4);
                labels[name]={line[1],line[3]};
            }
        }
        QJsonObject saved;
        QFile state(progress);
        if(state.exists()){
            if(!state.open(QIODevice::ReadOnly))throw state.errorString();
            auto obj=QJsonDocument::fromJson(state.readAll()).object();
            if(!obj["clips"].isObject())throw QString("标注存档无法读取，请检查 ")+progress;
            saved=obj["clips"].toObject();
            speaker=obj["speaker"].toString();
        }
        QStringList files;
        QDirIterator it(dir,{"*.wav","*.flac","*.ogg","*.mp3","*.m4a","*.opus","*.aac","*.wma"},
                        QDir::Files|QDir::NoSymLinks,QDirIterator::Subdirectories);
        while(it.hasNext())files<<root.relativeFilePath(it.next());
        if(files.isEmpty())throw QString("所选目录没有支持的音频");
        QCollator order; order.setNumericMode(true);
        std::sort(files.begin(),files.end(),order);
        for(const auto &file:files){
            Clip c;c.file=file;
            auto style=file.section('/',0,0);
            if(file.contains('/') && validStyle(style) && style!="原始音频")c.style=style;
            c.text=labels.value(file).second;
            QFileInfo info(root.filePath(file));
            QFile side(info.absolutePath()+"/"+info.completeBaseName()+".txt");
            if(c.text.isEmpty() && side.size()<16384 && side.open(QIODevice::ReadOnly))
                c.text=QString::fromUtf8(side.readAll()).simplified();
            if(saved.contains(file)){
                auto j=saved[file].toObject();c.text=j["text"].toString();
                c.style=j["style"].toString();c.skip=j["skip"].toBool();
                c.start=j["start"].toInt();c.end=j["end"].toInt();
            }
            clips.append(c);
        }
    }
    bool save() const {
        QJsonObject entries;
        for(const auto &c:clips)entries.insert(c.file,QJsonObject{{"style",c.style},{"text",c.text},
                                                             {"start",c.start},{"end",c.end},{"skip",c.skip}});
        auto data=QJsonDocument(QJsonObject{{"root",dir},{"clips",entries},{"speaker",speaker}}).toJson();
        QSaveFile f(progress);
        return f.open(QIODevice::WriteOnly)&&f.write(data)==data.size()&&f.commit();
    }
};

class Editor:public QWidget {
    Project project;
    QString sessions;
    int cur=-1,ms=0,generation=0;
    bool filling=false,dirty=false,exporting=false;
    QLineEdit *speaker=new QLineEdit,*search=new QLineEdit,*text=new QLineEdit;
    QLabel *count=new QLabel,*title=new QLabel,*length=new QLabel,*status=new QLabel,*saveState=new QLabel;
    QListWidget *list=new QListWidget;
    QComboBox *style=new QComboBox,*filter=new QComboBox;
    QPushButton *play,*exportButton;
    QCheckBox *skip=new QCheckBox("跳过此条"),*autoplay=new QCheckBox("切换后播放");
    QProgressBar *progress=new QProgressBar;
    Wave *wave=new Wave;
    QDoubleSpinBox *start=new QDoubleSpinBox,*end=new QDoubleSpinBox;
    QTimer debounce,ticker;
    QBuffer buffer;
    QAudioOutput *player=nullptr;
    QByteArray pcm;
    QWidget *work=new QWidget;
    int playbackStart=0;
    QString info;
    QPushButton *btn(QString label,std::function<void()> fn,QString id={}) {
        auto b=new QPushButton(label);b->setObjectName(id);
        b->setCursor(Qt::PointingHandCursor);
        connect(b,&QPushButton::clicked,this,[fn]{fn();});return b;
    }
    QLabel *label(QString s,QString id="hint"){
        auto l=new QLabel(s);l->setObjectName(id);l->setTextFormat(Qt::PlainText);return l;
    }
    void key(QKeySequence seq,std::function<void()> f){
        auto k=new QShortcut(seq,this);connect(k,&QShortcut::activated,this,[f]{f();});
    }
    bool flush(){
        debounce.stop();
        if(!dirty)return true;
        if(!project.save()){saveState->setText("保存失败");status->setText(project.progress);return false;}
        dirty=false;saveState->setText("已自动保存");return true;
    }
    void stop(){
        ticker.stop();
        if(player){player->stop();delete player;player=nullptr;}
        buffer.close();wave->pos=-1;wave->update();play->setText("播放   F5");
    }
    void listen(){
        if(cur<0||pcm.isEmpty()||exporting)return;
        if(player){stop();return;}
        QAudioFormat fmt;fmt.setCodec("audio/pcm");fmt.setSampleRate(rate);fmt.setChannelCount(1);
        fmt.setSampleSize(16);fmt.setSampleType(QAudioFormat::SignedInt);fmt.setByteOrder(QAudioFormat::LittleEndian);
        auto &c=project.clips[cur];
        int a=offset(c.start),b=c.end?offset(c.end):pcm.size();
        buffer.setData(pcm.mid(a,b-a));
        buffer.open(QIODevice::ReadOnly);player=new QAudioOutput(fmt,this);
        if(qApp->arguments().contains("--self-test"))player->setVolume(0);
        playbackStart=c.start;player->start(&buffer);
        if(player->error()!=QAudio::NoError){stop();status->setText("无法打开音频输出设备");return;}
        play->setText("停止   F5");ticker.start(22);
    }
    void updateRow(int i){
        const auto &c=project.clips[i];auto item=list->item(i);
        auto prefix=c.skip?"—   ":c.ready()?"✓   ":"○   ";
        item->setText(prefix+(c.file.contains("/")?c.file.section("/",-2):c.file));
        item->setForeground(QColor(c.skip?"#86939f":c.ready()?"#83e2c9":"#e0e6ed"));
        item->setToolTip(c.file+"\n"+c.text);
    }
    void stats(){
        int done=0,omit=0;
        for(auto &c:project.clips){done+=c.ready();omit+=c.skip;}
        count->setText(QString("已标 %1    待标 %2    跳过 %3").arg(done).arg(project.clips.size()-done-omit).arg(omit));
        progress->setRange(0,qMax(1,project.clips.size()));progress->setValue(done+omit);
        exportButton->setEnabled(done>0);
    }
    void filtered(){
        int first=-1;
        for(int i=0;i<project.clips.size();++i){
            auto &c=project.clips[i];
            int mode=filter->currentIndex();
            bool show=(mode==0||(mode==1&&!c.ready()&&!c.skip)||(mode==2&&c.ready())||(mode==3&&c.skip))
                &&(c.file+" "+c.text).contains(search->text().trimmed(),Qt::CaseInsensitive);
            list->item(i)->setHidden(!show);
            if(show && first<0)first=i;
        }
        if(cur<0||list->item(cur)->isHidden()){
            bool typing=search->hasFocus();
            list->setCurrentRow(first);
            if(typing)search->setFocus();
        }
    }
    void change(){
        if(filling||cur<0)return;
        auto &c=project.clips[cur];c.text=text->text().trimmed();c.skip=skip->isChecked();
        c.style=style->currentText().trimmed();project.speaker=speaker->text().trimmed();
        dirty=true;debounce.start(350);saveState->setText("正在保存…");updateRow(cur);stats();
    }
    void range(int a,int b,bool record){
        if(ms<10||cur<0)return;
        a=qBound(0,a,ms-10);b=qBound(a+10,b,ms);
        QSignalBlocker sa(start),sb(end);
        start->setRange(0,(ms-10)/1000.);end->setRange(.01,ms/1000.);
        start->setValue(a/1000.);end->setValue(b/1000.);
        wave->left=double(a)/ms;wave->right=double(b)/ms;wave->update();
        length->setText(QString::number((b-a)/1000.,'f',3)+" s");
        status->setText(b-a<2000||b-a>14000?"建议单句保留 2–14 秒，仍可按当前范围导出":info);
        if(record){stop();auto &c=project.clips[cur];c.start=a;c.end=b==ms?0:b;change();}
    }
    void select(int i){
        stop();++generation;cur=i;ms=0;pcm.clear();wave->setPcm(pcm);
        work->setEnabled(i>=0);play->setEnabled(false);
        if(i<0){title->setText("没有匹配的音频");text->clear();length->clear();return;}
        auto &c=project.clips[i];filling=true;
        title->setText(QFontMetrics(title->font()).elidedText(c.file,Qt::ElideMiddle,420));
        title->setToolTip(c.file);
        style->setCurrentText(c.style);text->setText(c.text);skip->setChecked(c.skip);
        filling=false;text->setFocus();text->selectAll();
        length->setText("读取中…");info=QString("第 %1 条，共 %2 条").arg(i+1).arg(project.clips.size());
        status->setText(info);
        auto watch=new QFutureWatcher<QPair<QByteArray,QString>>(this);
        connect(watch,&QFutureWatcherBase::finished,this,[this,watch,ticket=generation]{
            watch->deleteLater();if(ticket!=generation)return;
            auto result=watch->result();
            if(!result.second.isEmpty()){status->setText(result.second);length->setText("读取失败");return;}
            pcm=result.first;ms=duration(pcm);wave->setPcm(pcm);
            auto &c=project.clips[cur];
            if(c.start<0||c.start>=ms-9||(c.end && (c.end>ms||c.end<c.start+10))){
                c.start=c.end=0;change();
            }
            range(c.start,c.end?c.end:ms,false);
            play->setEnabled(true);
            if(autoplay->isChecked() && !exporting)listen();
        });
        watch->setFuture(QtConcurrent::run([file=project.dir+"/"+c.file]() -> QPair<QByteArray,QString>{
            try{return {decode(file),{}};}catch(QString e){return {{},e};}
        }));
    }
    void moveBy(int delta){
        if(cur<0||exporting)return;
        int next=cur+delta;
        while(next>=0&&next<list->count()&&list->item(next)->isHidden())next+=delta;
        if(next>=0&&next<list->count())list->setCurrentRow(next);
        else {flush();status->setText(delta>0?"已到最后一条":"已到第一条");}
        if(filter->currentIndex()!=0)filtered();
    }
    void open(const QString &folder){
        if(folder.isEmpty()||exporting)return;
        if(!flush()){QMessageBox::warning(this,"无法保存","请先检查存档目录。");return;}
        try {
            Project next;next.load(folder,sessions);
            stop();cur=-1;list->clear();project=next;
            speaker->setText(project.speaker);
            for(int i=0;i<project.clips.size();i++){list->addItem("");updateRow(i);}
            filter->setCurrentIndex(0);search->clear();filtered();list->setCurrentRow(0);
            stats();speaker->setEnabled(true);
            saveState->setText(QFileInfo::exists(project.progress)?"已恢复进度":"本地项目");
            saveState->setToolTip(project.progress);
        }catch(QString e){QMessageBox::warning(this,"打开失败",e);}
    }
    void saveDataset(){
        if(!flush()||exporting)return;
        if(speaker->text().trimmed().isEmpty()){speaker->setFocus();status->setText("请填写说话人名称");return;}
        int n=0;
        for(const auto &c:project.clips)n+=c.ready();
        auto parent=QFileDialog::getExistingDirectory(this,QString("选择保存位置 · 将导出 %1 条已标注语音").arg(n));
        if(parent.isEmpty())return;
        QString path=parent+"/JP_"+QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
        auto root=QDir(project.dir).canonicalPath()+"/";
        if((QDir(parent).canonicalPath()+"/").startsWith(root,Qt::CaseInsensitive)){
            QMessageBox::warning(this,"请选择其他目录","请将数据集导出到原始音频目录以外。");return;
        }
        stop();exporting=true;
        QProgressDialog progress("整理音频并生成 esd.list","取消",0,n,this);
        progress.setWindowTitle("导出 JP-Extra");progress.setMinimumDuration(0);
        progress.setWindowModality(Qt::ApplicationModal);progress.setAutoReset(false);
        progress.show();
        QString error=exportClips(project.clips,project.speaker,project.dir,path,[&](int i){
            progress.setValue(i);QApplication::processEvents();return !progress.wasCanceled();
        });
        progress.close();exporting=false;
        if(!error.isEmpty())QMessageBox::warning(this,"未完成导出",error);
        else {status->setText(QString("已导出 %1 条语音").arg(n));QDesktopServices::openUrl(QUrl::fromLocalFile(path));}
    }
    void closeEvent(QCloseEvent *e) override{
        if(exporting||!flush())e->ignore();else QWidget::closeEvent(e);
    }
    void dragEnterEvent(QDragEnterEvent *e) override{
        if(!exporting&&e->mimeData()->hasUrls() && !e->mimeData()->urls().isEmpty()&&QFileInfo(e->mimeData()->urls()[0].toLocalFile()).isDir())
            e->acceptProposedAction();
    }
    void dropEvent(QDropEvent *e) override{open(e->mimeData()->urls()[0].toLocalFile());}
public:
    ~Editor() override { stop(); }
    Editor(QString storage):sessions(storage) {
        setWindowTitle("JP-Lite · JP-Extra 语音标注");setAcceptDrops(true);resize(1050,674);
        setStyleSheet(R"(
          QWidget{font:10pt "Microsoft YaHei UI";color:#e6edf2;background:#10161e}
          QCheckBox{spacing:8px}
          QCheckBox::indicator{width:15px;height:15px;border-radius:4px;border:1px solid #6e8499;background:#111b25}
          QCheckBox::indicator:checked{background:#75e2c5;border:1px solid #75e2c5}
          QCheckBox::indicator:hover{border:1px solid #adfae7}
          QScrollBar:vertical{width:9px;background:#14202b}
          QScrollBar::handle:vertical{min-height:20px;border-radius:4px;background:#456171}
          QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0}
          QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical{background:transparent}
          QFrame#panel,QWidget#panel{background:#18212b;border-radius:16px}
          #panel QLabel,#panel QCheckBox{background:transparent}
          QLabel#heading{font-size:16pt;font-weight:bold} QLabel#hint{color:#93a7b9}
          QLabel#brand{color:#75e2c5;font-weight:600;font-size:12pt}
          QLineEdit,QDoubleSpinBox,QComboBox{padding:8px;background:#111b25;border:1px solid #344454;border-radius:7px}
          QLineEdit:focus,QDoubleSpinBox:focus,QComboBox:focus{border-color:#67cdb5}
          QLineEdit#sentence{font:14pt "Yu Gothic UI","Microsoft YaHei UI";padding:14px}
          QPushButton{padding:9px 15px;background:#273545;border:1px solid #34485b;border-radius:8px}
          QPushButton:hover{background:#35495b}QPushButton#main{background:#7be2c6;color:#142b28;font-weight:600;border:1px solid #7be2c6}
          QPushButton#main:hover{background:#a1f3d9}QPushButton:disabled,QPushButton#main:disabled{background:#27333d;color:#708493;border-color:#34414a}
          QListWidget{background:transparent;border:none;outline:none}
          QListWidget::item{padding:9px;border-radius:6px}QListWidget::item:selected{background:#294849;color:#b7ffeb}
          QProgressBar{background:#30424d;border:none;border-radius:3px}QProgressBar::chunk{background:#79ddc2;border-radius:3px}
        )");
        auto body=new QVBoxLayout(this);body->setContentsMargins(22,18,22,18);body->setSpacing(16);
        auto top=new QHBoxLayout;body->addLayout(top);
        top->addWidget(label("JP-Lite","brand"));top->addSpacing(8);top->addWidget(label("语音标注","heading"));top->addStretch();
        saveState->setObjectName("hint");top->addWidget(saveState);top->addSpacing(10);
        top->addWidget(btn("打开音频目录",[this]{open(QFileDialog::getExistingDirectory(this,"选择音频文件夹或项目目录"));}));
        exportButton=btn("导出数据集",[this]{saveDataset();},"main");top->addWidget(exportButton);
        auto pair=new QHBoxLayout;body->addLayout(pair,1);pair->setSpacing(16);
        auto side=new QWidget;side->setObjectName("panel");side->setFixedWidth(315);pair->addWidget(side);
        auto panel=new QVBoxLayout(side);panel->setContentsMargins(16,18,16,16);panel->setSpacing(12);
        panel->addWidget(label("说话人"));speaker->setPlaceholderText("角色名，如 Haru");panel->addWidget(speaker);
        panel->addWidget(count);progress->setTextVisible(false);progress->setFixedHeight(6);panel->addWidget(progress);
        auto query=new QHBoxLayout;search->setPlaceholderText("查找文件或台词");search->setClearButtonEnabled(true);
        query->addWidget(search,1);filter->setMinimumWidth(88);filter->addItems({"全部","待标","已标","跳过"});query->addWidget(filter);panel->addLayout(query);
        panel->addWidget(list,1);
        work->setObjectName("panel");pair->addWidget(work,1);
        auto page=new QVBoxLayout(work);page->setContentsMargins(22,20,22,20);page->setSpacing(14);
        auto head=new QHBoxLayout;title->setObjectName("heading");title->setTextFormat(Qt::PlainText);
        title->setText("拖入音频文件夹开始标注");head->addWidget(title,1);length->setObjectName("brand");
        head->addWidget(length);page->addLayout(head);page->addWidget(wave,1);
        auto controls=new QHBoxLayout;
        play=btn("播放   F5",[this]{listen();},"main");controls->addWidget(play);controls->addStretch();
        for(auto box:{start,end}){box->setButtonSymbols(QAbstractSpinBox::NoButtons);box->setDecimals(3);box->setSingleStep(.05);box->setSuffix(" s");box->setMinimumWidth(118);}
        controls->addWidget(start);controls->addWidget(label("至"));controls->addWidget(end);
        controls->addWidget(btn("重置",[this]{range(0,ms,true);}));page->addLayout(controls);
        auto hints=new QHBoxLayout;hints->addWidget(label("拖动波形选取保留范围"));hints->addStretch();hints->addWidget(autoplay);page->addLayout(hints);
        auto row=new QHBoxLayout;row->addWidget(label("日语台词"));row->addStretch();row->addWidget(label("风格"));
        style->setEditable(true);style->addItems({"Normal","Happy","Serious","Soft","Sad","Angry","Shy","Surprised"});style->setMinimumWidth(155);
        row->addWidget(style);page->addLayout(row);
        text->setObjectName("sentence");text->setPlaceholderText("输入日语原文，按 Enter 继续下一条");page->addWidget(text);
        auto actions=new QHBoxLayout;actions->addWidget(skip);actions->addStretch();
        actions->addWidget(btn("上一条",[this]{moveBy(-1);}));actions->addWidget(btn("下一条   Enter",[this]{moveBy(1);},"main"));page->addLayout(actions);
        auto footer=new QHBoxLayout;status->setObjectName("hint");footer->addWidget(status,1);
        footer->addWidget(label("F5  播放 / 停止      Ctrl + ← / →  切换"));body->addLayout(footer);
        status->setText("支持 WAV、OGG、FLAC、MP3 等格式");debounce.setSingleShot(true);
        connect(&debounce,&QTimer::timeout,this,[this]{flush();});
        connect(&ticker,&QTimer::timeout,this,[this]{
            if(!player||player->state()==QAudio::IdleState||player->state()==QAudio::StoppedState){stop();return;}
            wave->pos=(playbackStart+player->processedUSecs()/1000.)/qMax(1,ms);wave->update();
        });
        connect(list,&QListWidget::currentRowChanged,this,[this](int i){select(i);});
        connect(search,&QLineEdit::textChanged,this,[this]{filtered();});
        connect(filter,&QComboBox::currentTextChanged,this,[this]{filtered();});
        connect(speaker,&QLineEdit::textEdited,this,[this](QString value){project.speaker=value.trimmed();dirty=true;debounce.start(350);});
        connect(text,&QLineEdit::textChanged,this,[this]{change();});
        connect(skip,&QCheckBox::toggled,this,[this]{change();});
        connect(style,&QComboBox::currentTextChanged,this,[this]{change();});
        for(auto box:{start,end})connect(box,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[this](double){
            range(qRound(start->value()*1000),qRound(end->value()*1000),true);
        });
        wave->changed=[this](double a,double b){range(qRound(ms*a),qRound(ms*b),true);};
        connect(text,&QLineEdit::returnPressed,this,[this]{moveBy(1);});
        key(Qt::Key_F5,[this]{listen();});key(QKeySequence("Ctrl+Left"),[this]{moveBy(-1);});
        key(QKeySequence("Ctrl+Right"),[this]{moveBy(1);});
        speaker->setEnabled(false);work->setEnabled(false);stats();
    }
    void loadPath(const QString &path){open(path);}


    int check(const QString &source,const QString &dest,const QString &png){
        try{
            if(ms<100||cur!=0||project.clips.isEmpty()||project.speaker.isEmpty())return 10;
            if(!grab().save(png))return 11;
            if(project.clips.size()>1){moveBy(1);if(cur!=1)return 19;moveBy(-1);}
            QEventLoop wait;
            QTimer::singleShot(550,&wait,&QEventLoop::quit);wait.exec();
            if(ms<100||cur!=0)return 20;
            listen();if(!player)return 12;stop();
            Clip original=project.clips[cur];
            text->setText("こんにちは。");range(10,ms-10,true);skip->setChecked(true);
            if(!flush())return 13;
            Project saved;saved.load(source,sessions);
            auto c=saved.clips.first();
            if(c.text!="こんにちは。"||!c.skip||c.start!=10||c.end!=ms-10)return 14;
            auto run=[&]{return exportClips(project.clips,project.speaker,project.dir,dest,[](int){return true;});};
            skip->setChecked(false);
            project.clips[cur]=original;
            if(!run().isEmpty()||run().isEmpty())return 15;
            Project check;check.load(dest,sessions);
            if(check.clips.size()!=project.clips.size())return 16;
            for(auto &clip:check.clips)if(!clip.ready())return 17;
            return 0;
        }catch(QString){return 18;}
    }
};

int main(int argc,char **argv){
    QApplication::setAttribute(Qt::AA_EnableHighDpiScaling);
    QApplication app(argc,argv);
    app.setStyle("Fusion");
    auto args=app.arguments();
    bool test=args.value(1)=="--self-test";
    QTemporaryDir scratch;
    if(test && (args.size()!=5||!scratch.isValid()))return 9;
    Editor editor(test?scratch.path():QDir::cleanPath(app.applicationDirPath()+"/../../sessions"));
    if(!test)editor.show();
    if(args.size()>1)editor.loadPath(QFileInfo(args.at(test?2:1)).absoluteFilePath());
    if(test)QTimer::singleShot(2000,&editor,[&]{app.exit(editor.check(args.at(2),args.at(3),args.at(4)));});
    return app.exec();
}
int WINAPI WinMain(HINSTANCE,HINSTANCE,LPSTR,int){return main(__argc,__argv);}
